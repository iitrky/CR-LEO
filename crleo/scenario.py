"""LEO-terrestrial sandbox: geometry, channel and large-scale SINR generation.

All quantities are generated on a 0.1 s grid. The large-scale channel is
policy independent, so every handover policy is evaluated on identical
channel realisations (common random numbers).
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.signal import lfilter

RE = 6371.0          # Earth radius [km]
MU = 398600.4418     # Earth GM [km^3/s^2]
C = 299792.458       # speed of light [km/s]


@dataclass
class Cfg:
    T: float = 1200.0            # episode length [s]
    dt: float = 0.1              # physical step [s]
    n_users: int = 40
    frac_sea: float = 0.6
    # LEO layer (3GPP TR 38.821 S-band, LEO-600 set-1 style)
    h_sat: float = 600.0
    f_sat: float = 2.0e9
    eirp_dbw_mhz: float = 34.0
    scs_sat: float = 15e3
    nf_ue: float = 7.0
    plane_sep: float = 900.0     # cross-track plane spacing [km]
    sat_sep: float = 1400.0      # along-track spacing [km]
    track_heading: float = 60.0  # ground-track heading [deg]
    beam_d: float = 50.0         # moving-beam diameter [km]
    min_elev: float = 25.0       # eligibility elevation [deg]
    nlos_cl: float = 19.0        # clutter loss for NLOS satellite links [dB]
    # terrestrial layer
    f_ter: float = 3.5e9
    scs_ter: float = 30e3
    eirp_re_ter: float = 29.0    # dBm per RE incl. antenna gain
    coast_amp: float = 5.0
    coast_per: float = 80.0
    coast_spacing: float = 12.0
    inland_spacing: float = 25.0
    h_coast: float = 45.0
    h_inland: float = 30.0
    region_x: float = 200.0
    sigma_sea: float = 4.0
    sigma_land: float = 8.0
    # measurement impairments
    meas_sigma: float = 1.0
    ff_sat: float = 1.0
    ff_sea: float = 2.5
    ff_land: float = 3.0
    gnss_loss: bool = False
    gnss_drift: float = 0.02     # km/s dead-reckoning error growth under GNSS loss
    extra: dict = field(default_factory=dict)


def fspl(d_km, f):
    return 20 * np.log10(d_km * 1e3) + 20 * np.log10(f) - 147.55


def coast_y(cfg, x):
    return cfg.coast_amp * np.sin(2 * np.pi * x / cfg.coast_per)


# ---------------------------------------------------------------- topology
def make_topology(cfg, rng):
    xs = np.arange(cfg.coast_spacing / 2, cfg.region_x, cfg.coast_spacing)
    coast = np.stack([xs, coast_y(cfg, xs) - 1.0, np.full_like(xs, cfg.h_coast)], 1)
    xi = np.arange(cfg.inland_spacing / 2, cfg.region_x, cfg.inland_spacing)
    inland = np.stack([xi, np.full_like(xi, -15.0) + coast_y(cfg, xi),
                       np.full_like(xi, cfg.h_inland)], 1)
    gnb = np.concatenate([coast, inland], 0)
    # satellites: straight ground tracks in local frame
    v_orb = np.sqrt(MU / (RE + cfg.h_sat))
    vg = v_orb * RE / (RE + cfg.h_sat)
    c0 = rng.uniform(0, cfg.plane_sep)
    sats = []
    for k in range(-3, 4):
        ck = c0 + k * cfg.plane_sep - cfg.plane_sep / 2
        if abs(ck) > 1350:
            continue
        ph = rng.uniform(0, cfg.sat_sep)
        smin, smax = -1700 - vg * cfg.T, 1700
        for s0 in np.arange(smin + ph, smax, cfg.sat_sep):
            sats.append((ck, s0))
    sats = np.array(sats)
    return dict(gnb=gnb, sats=sats, vg=vg, v_orb=v_orb)


def make_users(cfg, rng):
    n = int(round(cfg.T / cfg.dt))
    U = cfg.n_users
    sea = rng.random(U) < cfg.frac_sea
    pos = np.zeros((U, n, 2))
    speed = np.where(sea, rng.uniform(5, 15, U), rng.uniform(15, 30, U)) / 1000.0  # km/s
    hr = np.where(sea, rng.uniform(4, 15, U), 1.5)
    for u in range(U):
        x = rng.uniform(20, cfg.region_x - 20)
        if sea[u]:
            y = coast_y(cfg, x) + rng.uniform(5, 55)
            hd = rng.uniform(0, 2 * np.pi)
            drift = rng.normal(0, 0.0005, 2)        # sea-current drift [km/s]
        else:
            y = coast_y(cfg, x) - rng.uniform(1, 20)
            hd = rng.choice([0, np.pi]) + rng.normal(0, 0.2)
            drift = np.zeros(2)
        for t in range(n):
            hd += rng.normal(0, 0.01 if sea[u] else 0.02)
            vx = speed[u] * np.cos(hd) + drift[0]
            vy = speed[u] * np.sin(hd) + drift[1]
            x += vx * cfg.dt
            y += vy * cfg.dt
            cy = coast_y(cfg, x)
            if sea[u] and (y < cy + 2 or y > cy + 70):
                hd = -hd; y = np.clip(y, cy + 2, cy + 70)
            if (not sea[u]) and (y > cy - 0.5 or y < cy - 25):
                hd = -hd; y = np.clip(y, cy - 25, cy - 0.5)
            if x < 5 or x > cfg.region_x - 5:
                hd = np.pi - hd; x = np.clip(x, 5, cfg.region_x - 5)
            pos[u, t] = (x, y)
    return dict(pos=pos, sea=sea, speed=speed, hr=hr)


# ---------------------------------------------------------------- channel
P_LOS_RURAL = np.array([78.2, 86.9, 91.9, 92.9, 93.5, 94.0, 94.9, 95.2, 99.8]) / 100
SIG_LOS = np.array([1.79, 1.14, 1.14, 0.92, 1.42, 1.56, 0.85, 0.72, 0.72])
EL_GRID = np.arange(10, 91, 10)


def _ar1(x, rho):
    """AR(1) filter along axis 1 with unit stationary variance."""
    return lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], x, axis=0)


def sat_geometry(cfg, topo, pos, t):
    """pos: (U,n,2) km; t: (n,) s -> elev, slant, along, cross rel. per sat."""
    hd = np.deg2rad(cfg.track_heading)
    ua = np.array([np.cos(hd), np.sin(hd)]); un = np.array([-np.sin(hd), np.cos(hd)])
    pa = pos @ ua; pc = pos @ un                                   # (U,n)
    sa = topo["sats"][:, 1][None, None, :] + topo["vg"] * t[None, :, None]
    sc = topo["sats"][:, 0][None, None, :]
    da = sa - pa[..., None]; dc = sc - pc[..., None]               # (U,n,S)
    g = np.sqrt(da ** 2 + dc ** 2)
    th = g / RE
    rs = RE + cfg.h_sat
    slant = np.sqrt(RE ** 2 + rs ** 2 - 2 * RE * rs * np.cos(th))
    elev = np.rad2deg(np.arctan2(np.cos(th) - RE / rs, np.sin(th)))
    return elev, slant, da, dc


def generate(cfg, seed):
    rng = np.random.default_rng(seed)
    topo = make_topology(cfg, rng)
    users = make_users(cfg, rng)
    n = int(round(cfg.T / cfg.dt)); t = np.arange(n) * cfg.dt
    U = cfg.n_users; G = len(topo["gnb"]); S = len(topo["sats"]); N = G + S
    pos = users["pos"]
    rsrp = np.full((U, n, N), -200.0, np.float32)
    sinr = np.full((U, n, N), -40.0, np.float32)
    elev_all = np.zeros((U, n, S), np.float32)
    rate_all = np.zeros((U, n, S), np.float32)
    dopp_all = np.zeros((U, n, S), np.float32)
    tca_all = np.zeros((U, n, S), np.float32)
    dist_g = np.zeros((U, n, G), np.float32)
    # ---------------- terrestrial
    gx, gy, gh = topo["gnb"].T
    d2 = np.sqrt((pos[..., 0:1] - gx) ** 2 + (pos[..., 1:2] - gy) ** 2)  # (U,n,G) km
    d2 = np.maximum(d2, 0.03)
    dist_g[:] = d2
    lam = C * 1e3 / cfg.f_ter / 1e3  # m -> use metres below
    lam_m = 3e8 / cfg.f_ter
    pl = np.zeros_like(d2)
    for u in range(U):
        hr = users["hr"][u]
        d = d2[u]
        if users["sea"][u]:
            dm = d * 1e3
            dphi = 4 * np.pi * gh * hr / (lam_m * dm)
            gamma = -0.9
            two = np.abs(1 + gamma * np.exp(1j * dphi))
            p = fspl(d, cfg.f_ter) - 20 * np.log10(np.maximum(two, 0.1))
            dh = 4.12 * (np.sqrt(gh) + np.sqrt(hr))
            p = p + np.where(d > dh, 2.0 * (d - dh), 0.0)
            sig = cfg.sigma_sea; dcor = 0.2
        else:
            d3 = np.sqrt((d * 1e3) ** 2 + (gh - hr) ** 2)
            W, h = 20.0, 5.0
            p = (161.04 - 7.1 * np.log10(W) + 7.5 * np.log10(h)
                 - (24.37 - 3.7 * (h / gh) ** 2) * np.log10(gh)
                 + (43.42 - 3.1 * np.log10(gh)) * (np.log10(d3) - 3)
                 + 20 * np.log10(cfg.f_ter / 1e9)
                 - (3.2 * np.log10(11.75 * hr) ** 2 - 4.97)) - 18.0
            sig = cfg.sigma_land; dcor = 0.12
        rho = np.exp(-users["speed"][u] * cfg.dt / dcor)
        sh = _ar1(rng.standard_normal((n, G)), rho) * sig
        pl[u] = p + sh
    rx_g = cfg.eirp_re_ter - pl                                   # (U,n,G)
    # slowly varying cell load
    load = np.clip(0.3 + 0.15 * _ar1(rng.standard_normal((n, G)), np.exp(-cfg.dt / 20)), 0.1, 0.95)
    noise_g = -174 + 10 * np.log10(cfg.scs_ter) + cfg.nf_ue
    lin = 10 ** (rx_g / 10)
    itot = 0.25 * (lin * load[None]).sum(-1, keepdims=True)
    sinr_g = rx_g - 10 * np.log10(10 ** (noise_g / 10) + itot - 0.25 * lin * load[None])
    rsrp[..., :G] = rx_g; sinr[..., :G] = sinr_g
    # ---------------- satellites
    elev, slant, da, dc = sat_geometry(cfg, topo, pos, t)
    eta = np.rad2deg(np.arcsin(np.clip(RE * np.cos(np.deg2rad(elev)) / (RE + cfg.h_sat), -1, 1)))
    p_re = cfg.eirp_dbw_mhz + 30 - 10 * np.log10(1e6 / cfg.scs_sat)
    lb = 1.5 * (np.sin(np.pi * da / cfg.beam_d) ** 2 + np.sin(np.pi * dc / cfg.beam_d) ** 2)
    lscan = 3.0 * (eta / 60.0) ** 2
    el_c = np.clip(elev, 10, 90)
    sig_s = np.interp(el_c, EL_GRID, SIG_LOS)
    plos = np.interp(el_c, EL_GRID, P_LOS_RURAL)
    rx_s = np.empty_like(elev)
    for u in range(U):
        sh = _ar1(rng.standard_normal((n, S)), np.exp(-cfg.dt / 5.0))
        base = p_re - fspl(slant[u], cfg.f_sat) - lb[u] - lscan[u] - 0.5 + sh * sig_s[u]
        if not users["sea"][u]:
            lat = _ar1(rng.standard_normal((n, S)), np.exp(-cfg.dt / 3.0))
            from scipy.stats import norm
            nlos = norm.cdf(lat) > plos[u]
            base = base - nlos * (cfg.nlos_cl + 4.0 * rng.standard_normal((1, S)))
        rx_s[u] = base
    noise_s = -174 + 10 * np.log10(cfg.scs_sat) + cfg.nf_ue
    vis = elev >= 10
    lin_s = np.where(vis, 10 ** (rx_s / 10), 0)
    i_inter = 0.1 * (lin_s.sum(-1, keepdims=True) - lin_s) / 3.0
    i_intra = lin_s * 10 ** (-(14.0 - lb) / 10)
    sinr_s = rx_s - 10 * np.log10(10 ** (noise_s / 10) + i_inter + i_intra)
    rsrp[..., G:] = np.where(vis, rx_s, -200)
    sinr[..., G:] = np.where(vis, sinr_s, -40)
    # ephemeris derived features
    elev_all[:] = elev
    rate_all[:] = np.gradient(elev, cfg.dt, axis=1)
    sl_rate = np.gradient(slant, cfg.dt, axis=1)                  # km/s
    dopp_all[:] = -sl_rate / C * cfg.f_sat                         # Hz
    tca_all[:] = da / topo["vg"]                                   # s until closest approach
    elig = np.zeros((U, n, N), bool)
    elig[..., :G] = sinr_g > -10
    elig[..., G:] = (elev >= cfg.min_elev) & (sinr_s > -10)
    delay = np.zeros((U, n, N), np.float32)
    delay[..., G:] = slant / C * 1e3                               # one-way ms (service link)
    return dict(cfg=cfg, topo=topo, users=users, rsrp=rsrp, sinr=sinr, elig=elig,
                elev=elev_all, rate=rate_all, dopp=dopp_all, tca=tca_all, dist_g=dist_g,
                load=load.astype(np.float32), delay=delay, G=G, S=S, N=N, n=n)

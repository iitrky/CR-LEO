"""Convert the Springer-style bibliography to IEEE Transactions reference style."""
import re
J = {"IEEE Netw": "IEEE Netw.", "IEEE Commun Surv Tutor": "IEEE Commun. Surveys Tuts.",
     "IEEE Commun Stand Mag": "IEEE Commun. Standards Mag.", "IEEE Commun Mag": "IEEE Commun. Mag.",
     "IEEE Internet Things J": "IEEE Internet Things J.", "Sci Rep": "Sci. Rep.", "IEEE Access": "IEEE Access",
     "IEEE Trans Commun": "IEEE Trans. Commun.", "IEEE Trans Veh Technol": "IEEE Trans. Veh. Technol.",
     "IEEE Trans Wirel Commun": "IEEE Trans. Wireless Commun.",
     "IEEE Trans Aerosp Electron Syst": "IEEE Trans. Aerosp. Electron. Syst.", "IEEE Commun Lett": "IEEE Commun. Lett.",
     "IEEE Veh Technol Mag": "IEEE Veh. Technol. Mag.", "Wirel Netw": "Wireless Netw.",
     "Mobile Netw Appl": "Mobile Netw. Appl.", "Ann Appl Stat": "Ann. Appl. Statist.",
     "Found Trends Mach Learn": "Found. Trends Mach. Learn.", "J Am Stat Assoc": "J. Amer. Statist. Assoc.",
     "IEEE Trans Mach Learn Commun Netw": "IEEE Trans. Mach. Learn. Commun. Netw.",
     "J Infrared Millim Terahertz Waves": "J. Infrared Millim. Terahertz Waves", "OPSEARCH": "OPSEARCH",
     "Discov Artif Intell": "Discover Artif. Intell."}


def name(a):
    a = a.strip()
    if a == "et al.": return "et al."
    toks = a.split()
    ini = toks[-1]
    if re.fullmatch(r"[A-Z]+", ini):
        sur = " ".join(toks[:-1])
    else:  # e.g. "Shamai (Shitz) S"
        ini = toks[-1]; sur = " ".join(toks[:-1])
    return " ".join(c + "." for c in ini) + " " + sur


def authors(s):
    etal = s.endswith(" et al.")
    s = s.replace(" et al.", "")
    names = [name(x) for x in s.split(",")]
    if etal: return names[0] + " \\emph{et al.}"
    if len(names) == 1: return names[0]
    if len(names) == 2: return names[0] + " and " + names[1]
    return ", ".join(names[:-1]) + ", and " + names[-1]


bib = open("../paper/bib.tex").read()
items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*)", bib)
out = ["\\begin{thebibliography}{%d}" % len(items)]
for key, txt in items:
    doi = re.search(r"\\doi\{([^}]+)\}", txt).group(1)
    m = re.match(r"(.*?) \((\d{4})\) (.*)", txt)
    au, yr, rest = m.groups()
    rest = re.sub(r"\s*\\doi\{[^}]+\}\s*$", "", rest).strip()
    if key == "K28":
        ref = (f"{authors(au)}, \\emph{{Algorithmic Learning in a Random World}}, 2nd ed. Cham, Switzerland: Springer, {yr}, "
               f"doi: \\href{{https://doi.org/{doi}}}{{{doi}}}.")
        out.append(f"\\bibitem{{{key}}} {ref}"); continue
    jr = sorted(J, key=len, reverse=True)
    for j in jr:
        idx = rest.rfind(". " + j + " ")
        if idx < 0 and rest.endswith(". " + j + " (online first).") is False:
            idx = rest.rfind(". " + j)
        if idx >= 0 and rest[idx + 2:].startswith(j):
            title, tail = rest[:idx], rest[idx + 2 + len(j):].strip(" .")
            break
    vol = iss = pp = None; note = ""
    if "early access" in tail: note = "early access"
    elif "online first" in tail: note = "early access"
    else:
        mm = re.match(r"(\d+)(?:\(([^)]+)\))?:(.+)", tail)
        vol, iss, pp = mm.groups()
    title = title[0].upper() + title[1:]
    parts = [f"{authors(au)}, ``{title},'' \\emph{{{J[j]}}}"]
    if vol: parts.append(f"vol. {vol}")
    if iss: parts.append(f"no. {iss}")
    if pp:
        parts.append(("pp. " + pp) if "--" in pp else ("Art. no. " + pp.replace("e", "e", 1)))
    if note: parts.append(note)
    parts.append(yr)
    ref = ", ".join(parts) + f", doi: \\href{{https://doi.org/{doi}}}{{{doi}}}."
    out.append(f"\\bibitem{{{key}}} {ref}")
out.append("\\end{thebibliography}")
open("bib_ieee.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out[1:6])); print(out[8]); print(out[-6]); print(out[-2])

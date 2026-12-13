from functools import lru_cache
import re
import numpy as np
import pandas as pd
import astropy.units as u
import astropy.constants as const
import warnings

# path to all atomic data files.
ATOMIC_DATA_CONFIG = {
    "He": {
        "work_per_ion": { # values as per Tarumi+23
            "He I": 593, # in eV
            "He II": 3076
        }
    },
    "Sr": {
        "levels":
                {"Sr II": ""},
        "A-values": 
                {"Sr II": "atomic_data/SrII_lines_NIST_all.csv"},
        "A-values-m24":
                {"Sr II": "atomic_data/Mulholland_supplemental_files/srii_lpm_qub.adf04"},
        "photoionization":
                {"Sr II": ""},
        "recombination":
                {"Sr II": "",
                "Sr III": "",
                "Sr IV": "",
                "Sr V": "",
            },
        "work_per_ion": {'Sr I': 124, # values as per Tarumi+23
                         'Sr II': 272,
                         'Sr III': 444,
                         'Sr IV': 608,
                         'Sr V': 822}

    },
    "Y": {
        "levels": 
            {"format": "adf04",
                "file_path": {
                    "Y II": "atomic_data/Mulholland_supplemental_files/yii_car_qub.adf04"
                }},
        "A-values": 
            {
                "Y II": "atomic_data/Mulholland_supplemental_files/yii_car_qub.adf04"
            },
        # Optional: overwrite the adf04 (Mulholland+24) A-values with log gf from a MOOG line list
        # wherever a line matches (e.g. linemake yII.moog = Biemont+11 HFR+CPOL). None = adf04 only.
        # Switch on with ATOMIC_DATA_CONFIG['Y']['A-values-override']['Y II'] = 'atomic_data/linemake/yII.moog'
        "A-values-override": {"Y II": None},
        "photoionization": {"Y II": "./atomic_data/photoionization/x3938.dat"},
        "recombination": {
                "Y II": {"DR": "atomic_data/recombination/yttrium/Y_II_I_adf09_DR.txt",
                         "RR": "atomic_data/recombination/yttrium/Y_II_I_adf48_RR.txt"},
                "Y III": {"DR": "atomic_data/recombination/yttrium/Y_III_II_adf09_DR.txt",
                         "RR": "atomic_data/recombination/yttrium/Y_III_II_adf48_RR.txt"},
                "Y IV": {"DR": "atomic_data/recombination/yttrium/Y_IV_III_adf09_DR.txt",
                         "RR": "atomic_data/recombination/yttrium/Y_IV_III_adf48_RR.txt"}
                },
        "work_per_ion": {
            "Y I": 180,
            "Y II": 337,
            "Y III": 475,
            }
        },
    "Zr": {},
    "Te": {},
    #"He": {} # deciding if I want to do this cleanly.
}

@lru_cache
def parse_adf04(file_path):
    """
    Reads a messy ADAS adf04 file and extracts energy levels, 
    A-values, and collision rates (Upsilons) into structured dictionaries.
    """
    with open(file_path, 'r') as f:
        # Read all lines, stripping whitespace and skipping completely empty lines
        lines = [line.strip() for line in f if line.strip()]
        
    # 1. Extract Global Header (Ion identifier, Z, core electrons, IP)
    header = lines.pop(0)
    
    # 2. Extract Energy Levels
    levels = {}
    # Regex to catch the ADAS term format: (multiplicity) L (J) at the end of the string.
    # Matches strings like "(1)0( 0.0)" or "( 2) 1 ( 1.5)"
    term_pattern = re.compile(r'\(\s*(\d+)\s*\)\s*(\d+)\s*\(\s*(\d+\.\d+)\s*\)$')
    while lines:
        line = lines.pop(0)
        if line == '-1':
            break # End of energy levels section
        
        # Example format: "1       4s24p65s2   (1)0( 0.0)               0.0000"
        parts = line.split()
        index = int(parts[0])
        energy = float(parts[-1])
        # Join the middle elements to capture both the configuration and the term
        config_term_raw = " ".join(parts[1:-1]) 
        
        # Attempt to split into Config and Quantum Numbers
        match = term_pattern.search(config_term_raw)
        
        if match:
            spin_multiplicity = int(match.group(1))
            l_val = int(match.group(2))
            j_val = float(match.group(3))
            j_multiplicity = 2*j_val+1
            # The config is everything before the matched term
            config = config_term_raw[:match.start()].strip()
            
            # Convert L integer to letter (default to string of int if beyond 'K')
            l_letter = 'SPDFGHIK'[l_val]
            
            # Clean up J for the string representation (e.g., 0.0 -> 0, but 1.5 stays 1.5)
            j_str = str(int(j_val)) if j_val.is_integer() else str(j_val)
            
            # Create standard LS notation (e.g., "1S0")
            ls_term = f"{spin_multiplicity}{l_letter}{j_str}"
            pretty_name = f"{config} {ls_term}"
            
            levels[index] = {
                'config': config,
                'multiplicity': j_multiplicity,
                'L': l_val,
                'J': j_val,
                'ls_term': ls_term,
                'pretty_name': pretty_name,
                'energy': energy
            }
        else:
            # Fallback just in case a level doesn't perfectly match the expected format
            levels[index] = {
                'config': config_term_raw,
                'pretty_name': config_term_raw, 
                'energy': energy
            }

    # Helper function to handle Fortran-style floats (e.g., "1.00+03" -> 1.00e+03)
    def parse_adas_float(s):
        # Finds the +/- followed by the 2-digit exponent at the very end of the string
        match = re.search(r'([+-]\d+)$', s)
        if match:
            exponent = match.group(1)
            mantissa = s[:-len(exponent)]
            return float(f"{mantissa}e{exponent}")
        return float(s)

    # 3. Extract Temperatures Header
    temp_line = lines.pop(0)
    temp_parts = temp_line.split()
    # Temperatures start from the 3rd column (index 2)
    temperatures = [parse_adas_float(t) for t in temp_parts[2:]]
    
    # 4. Extract Transitions & Collision Rates
    transitions = []
    
    # Regex Strategy: 
    # [+-]?\d+\.\d+[+-]\d+  -> Matches the exact pattern of the ADAS floats "X.XX+YY" or "-X.XX-YY"
    # |                     -> OR
    # [+-]?\d+              -> Matches the standalone level integers
    # This completely solves the missing-space issue between negative values.
    number_pattern = re.compile(r'[+-]?\d+\.\d+[+-]\d+|[+-]?\d+')
    
    while lines:
        line = lines.pop(0)
        if line == '-1':
            break # End of transitions table
            
        matches = number_pattern.findall(line)
        if len(matches) < 3:
            continue # Skip malformed lines just in case
            
        upper_level = int(matches[0])
        lower_level = int(matches[1])
        a_value = parse_adas_float(matches[2])
        
        # Parse all remaining matched floats as Upsilon collision rates
        upsilons = [parse_adas_float(m) for m in matches[3:]]
        
        transitions.append({
            'upper': upper_level,
            'lower': lower_level,
            'A_value': a_value,
            'upsilons': upsilons
        })
        
    return {
        'header': header,
        'levels': levels,
        'temperatures': temperatures,
        'transitions': transitions
    }

@lru_cache
def get_A_table_NIST(file_path=ATOMIC_DATA_CONFIG["Sr"]["A-values"]["Sr II"]):
    get_n = lambda n, l, count: (int(n)-1)*2 if count else (int(n)-1)
    nist_table = pd.read_csv(file_path, dtype=str)
    nist_table = nist_table.apply(lambda x: x.str.removeprefix("=\"").str.removesuffix("\"") if x.dtype == object else x, axis=1)
    nist_table = nist_table[(nist_table['Aki(s^-1)'] != "")] # drop lines of no interest
    
    # the above line doesn't get rid of NaNs if has managed to read it in a numeric way 
    nist_table.dropna(subset=['Aki(s^-1)'], inplace=True) 
    def get_state_name(config_series, term_series):
        n = config_series.str.findall("(\d+)(\w)(2?)").apply(lambda x: str(1+sum([get_n(*nlm) for nlm in x])))
        return n+term_series.str.replace("*", "")
    def get_full_state_name(configs, terms, J):
        return configs.apply(lambda s: s.split('.')[1]) + ' ' + terms + ' ' + J
    
    nist_table['lower_name'] = get_full_state_name(nist_table["conf_i"],
                                                   nist_table['term_i'],
                                                   nist_table['J_i'])
    nist_table['upper_name'] = get_full_state_name(nist_table['conf_k'],
                                                   nist_table['term_k'],
                                                   nist_table['J_k'])
    #nist_table["lower_name"] = get_state_name(nist_table["conf_i"], nist_table["term_i"])
    #nist_table["upper_name"] = get_state_name(nist_table["conf_k"], nist_table["term_k"])
    nist_table["A_rates"] = pd.to_numeric(nist_table["Aki(s^-1)"])
    nist_table["g_k"] = pd.to_numeric(nist_table["g_k"])
    nist_table["g_i"] = pd.to_numeric(nist_table["g_i"])
    return nist_table



@lru_cache
def get_A_rates_He(names):
    """
    Yes this method is specific to the helium model, because when Rasmus and Albert did the helium paper,
    they averaged fine structure levels.
    """
    nist_table = NLTE_model.get_A_table_helium()
    A_coefficients = np.zeros((len(names), len(names)))
    for (lower_name, upper_name, _), subtable in nist_table.groupby(["lower_name", "upper_name", "J_i"]):
        if not (lower_name in names and upper_name in names):
            continue

        weighted_A = np.average(subtable["A_rates"], weights = subtable["g_k"])
        A_coefficients[names.index(lower_name),names.index(upper_name)] += weighted_A
    return A_coefficients


def parse_energy_levels_adf(data):
    energies = []
    multiplicities = []
    names = []
    for level_id, level_data in data['levels'].items():
        energies.append(level_data['energy'])
        multiplicities.append(level_data['multiplicity'])
        names.append(level_data['pretty_name'])
    # the energies in the adf format are in cm-1
    energies = np.array(energies) / u.cm
    # convert to eV
    energies = energies.to('eV', equivalencies=u.spectral())
    return energies, np.array(multiplicities), names


def parse_A_table_from_adf(data):
    A_matrix = np.zeros((len(data['levels']), len(data['levels'])))
    for line in data['transitions']:
        # in the table the indexing starts at 1 (for ground state)
        # but in the rate matrix indices of course start at 0
        u = line['upper'] - 1
        l = line['lower'] - 1
        A_matrix[l,u] = line['A_value']
    return A_matrix


def _load_m24_A_rates(adf04_path, level_names):
    """
    Load Einstein A-values from Mulholland et al. (2024) Sr II adf04 file, aligned to `level_names`.
    ADAS placeholder values (A <= 1e-29) are treated as zero.
    """
    from fractions import Fraction
    names_no_parity = [n.replace('*', '') for n in level_names]
    name_to_idx = {n: idx for idx, n in enumerate(names_no_parity)}

    m24_states = pd.read_csv(adf04_path, sep=r'\s+', skiprows=1, nrows=24,
                             names=['Index', 'State Label', 'Term Digits', 'Energy (Round)'])
    m24_idx_to_target = {}
    for row_i in range(len(m24_states)):
        label = m24_states.iloc[row_i]['State Label']
        config, term = label.split('(')
        term = term[:-1]
        J = str(Fraction(m24_states.iloc[row_i]['Term Digits'].split('(')[-1][:-1]))
        full_name = ' '.join([config, term, J])
        if full_name in name_to_idx:
            m24_idx_to_target[row_i + 1] = name_to_idx[full_name]

    dat = pd.read_csv(adf04_path, sep=r'\s+', skiprows=27, skipfooter=28,
                      index_col=[0, 1], engine='python')
    A_col = dat.columns[0]
    A_mat = np.zeros((len(level_names), len(level_names)))
    for (u_m24, l_m24), val in dat[A_col].items():
        if u_m24 not in m24_idx_to_target or l_m24 not in m24_idx_to_target:
            continue
        A_val = float(str(val).replace('+', 'E+').replace('-', 'E-'))
        if A_val <= 1e-29:
            continue
        A_mat[m24_idx_to_target[l_m24], m24_idx_to_target[u_m24]] = A_val
    return A_mat


def get_A_rates(species, level_names, file_format='adf04'):
    element, ion_stage = species.split(' ')
    if element.lower() == 'sr':
        file_format = 'nist'
    file_path = ATOMIC_DATA_CONFIG[element]["A-values"][species]
    if file_format == 'nist':
        A_coefficients = np.zeros((len(level_names), len(level_names)))
        # Seed with Mulholland+24 R-Matrix A-values when available, then override with NIST where listed
        m24_path = ATOMIC_DATA_CONFIG[element].get("A-values-m24", {}).get(species)
        if m24_path:
            A_coefficients = _load_m24_A_rates(m24_path, level_names)
        nist_table = get_A_table_NIST(file_path)
        for (lower_name, upper_name, _), subtable in nist_table.groupby(["lower_name", "upper_name", "J_i"]):
            if not (lower_name in level_names and upper_name in level_names):
                continue
            A_coefficients[level_names.index(lower_name), level_names.index(upper_name)] = float(subtable['A_rates'].sum())
        return A_coefficients
    elif file_format == 'adf04':
        data = parse_adf04(file_path)
        A_table = parse_A_table_from_adf(data)
        override = ATOMIC_DATA_CONFIG[element].get("A-values-override", {}).get(species)
        if override:
            A_table, _ = override_A_with_moog(A_table, data, override)
        return A_table


"""
atomic_data_loader_Y.py
=======================
Yttrium (and Zr/lanthanide-ready) atomic-data loaders that slot into your existing
`atomic_data_loader.py`.  Everything here is keyed to the *ADF04 level order* -- i.e. to the
order of `States.names` you build from parse_adf04 -- because you decided ADF04 energies are
the master set.  The photoionization and recombination files use DIFFERENT, uncalibrated
theoretical structures, so each needs a cross-match onto the ADF04 levels; that cross-match
is the ONLY place names/quantum numbers are compared, and it is done once per species.

Depends on your existing parse_adf04() for the ADF04 file.  parse_x3938() and
parse_adas_recomb() are reproduced here (validated against your real adf09 DR file).

Returns, per process:
  * collisions:      an (n_states, n_states) matrix, index-aligned to States  -- no matching
  * photoionization: {state_index: (nu_Hz, sigma_cgs)}                        -- cross-matched
  * recombination:   alpha_levels(logT) -> (n_states,), alpha_tail(logT), plus the
                     total coefficients for the other ion stages                -- cross-matched

"""
RY_IN_CM = 109737.31568
LETTERS_STD  = "spdfghiklmnoq"     # NIST / adf04
LETTERS_ADAS = "spdfghijklmno"     # adf09/adf48 CODE strings use 'j' for l=7 (verified on your file)

# =====================================================================================
# configuration-string utilities (parity + a normalized key, style-agnostic)
# =====================================================================================
@lru_cache
def parse_config_shells(config_str: str, letters: str = LETTERS_STD) -> list | None:
    """Tokenize '4s24p64d5p' / '4D1 5P1' / '4d5s' -> [(n,l,occ),...] or None."""
    if config_str is None:
        return None
    s = str(config_str).strip().lower().replace(" ", "").replace(".", "")
    toks = re.findall(r"\d+|[a-z]", s)
    if not toks or not toks[0].isdigit():
        return None
    pairs, trailing, i = [], "", 0
    while i < len(toks):
        if toks[i].isdigit() and i + 1 < len(toks) and not toks[i + 1].isdigit():
            pairs.append([toks[i], toks[i + 1]]); i += 2
        elif toks[i].isdigit() and i == len(toks) - 1:
            trailing = toks[i]; i += 1
        else:
            return None
    shells = []
    for k, (run, letter) in enumerate(pairs):
        if letter not in letters:
            return None
        l = letters.index(letter)
        if k == 0:
            n_str, occ_prev = run, ""
        else:
            l_prev = shells[-1][1]; choice = None
            for n_len in (1, 2):
                if len(run) < n_len:
                    continue
                n_c, occ_c = run[-n_len:], run[:-n_len]
                if int(n_c) <= l:
                    continue
                if occ_c and not (1 <= int(occ_c) <= 4 * l_prev + 2):
                    continue
                choice = (n_c, occ_c); break
            n_str, occ_prev = choice if choice else (run[-1:], run[:-1])
        if k > 0:
            shells[-1][2] = int(occ_prev) if occ_prev else 1
        shells.append([int(n_str), l, 1])
    shells[-1][2] = int(trailing) if trailing else shells[-1][2]
    return [tuple(x) for x in shells]
 
def config_parity(config_str: str, letters: str = LETTERS_STD) -> int | None:
    sh = parse_config_shells(config_str, letters)
    return None if not sh else sum(l * occ for _n, l, occ in sh) % 2
 
 
# =====================================================================================
# 1. COLLISIONS from ADF04 -- index-aligned, no name matching needed
# =====================================================================================
#@lru_cache
# TODO: This parsed_adf04 dict makes it unhashable, so cannot cache it.
def get_collision_rates_adf04(states, T_e: float, parsed_adf04: dict) -> np.ndarray:
    """
    Build the electron-collision rate matrix (cm^3/s, multiply by n_e for a rate) directly
    from the already-parsed ADF04 upsilons.  Because States is BUILT from this same ADF04
    file, transition indices map straight onto States indices (i-1, j-1): there is nothing to
    cross-match.  This replaces the fragile name-matching in get_collision_rates_mulholland.
 
    parsed_adf04 = NLTE.atomic_data_loader.parse_adf04(path)   (temperatures + transitions)
    Convention matches your CollisionProcess: coeff[j_lower, i_upper] = excitation, and the
    reverse is set by detailed balance so C_ij/C_ji = g_i/g_j * exp(-dE/kT).
    """
    n = len(states.names)
    temps = np.asarray(parsed_adf04["temperatures"], float)
    g = np.asarray(states.multiplicities, float)
    E = states.energies.to(u.eV).value if hasattr(states.energies, "to") else np.asarray(states.energies)
    kT = (const.k_B * T_e * u.K).to(u.eV).value
    C = np.zeros((n, n))
    for tr in parsed_adf04["transitions"]:
        up, lo = tr["upper"] - 1, tr["lower"] - 1        # ADF04 is 1-indexed
        if up >= n or lo >= n or up < 0 or lo < 0:
            continue
        ups = np.asarray(tr["upsilons"], float)
        if ups.size == 0:
            continue
        # interpolate the (dimensionless) effective collision strength to T_e
        m = min(len(temps), len(ups))
        upsilon = np.interp(T_e, temps[:m], ups[:m])
        dE = abs(E[up] - E[lo])
        # de-excitation (upper->lower): 8.63e-6 / (g_up sqrt(T)) * Upsilon
        q_deexc = 8.63e-6 / (g[up] * np.sqrt(T_e)) * upsilon
        # excitation (lower->upper) by detailed balance
        q_exc = g[up] / g[lo] * np.exp(-dE / kT) * q_deexc
        C[lo, up] = q_deexc      # rate INTO lower FROM upper  (matches your matrix convention)
        C[up, lo] = q_exc        # rate INTO upper FROM lower
    return C
 
 
# =====================================================================================
# 2. PHOTOIONIZATION from x3938.dat (Fernandez-Menchero) -- cross-matched onto ADF04
# =====================================================================================
@lru_cache
def parse_x3938(path: str) -> tuple[pd.DataFrame, dict]:
    """
    Blocks:  i NZ NE iSLP 2J E_IP[Ry] N_points  followed by N_points rows (E[Ry], sigma[Mb]).
    Returns (levels_df, cross) with cross[i]=(E_ry, sigma_Mb) and a reconstructed level energy
    (E_ground_IP - E_level_IP), plus mult/L/parity/2J decoded from iSLP=100*(2S+1)+10*L+parity.
    """
    levels, cross = [], {}
    with open(path) as f:
        lines = f.readlines()
    pos = 0
    while pos < len(lines):
        parts = lines[pos].split()
        if len(parts) < 7:
            pos += 1; continue
        i, NZ, NE, iSLP, twoJ, E_IP, N = (float(x) for x in parts[:7])
        i, iSLP, twoJ, N = int(i), int(iSLP), int(twoJ), int(N)
        pos += 1
        block = lines[pos:pos + N]; pos += N
        dat = np.array([[float(x) for x in l.split()[:2]] for l in block if l.split()])
        levels.append(dict(idx=i, mult=iSLP // 100, L=(iSLP // 10) % 10, parity=iSLP % 10,
                           twoJ=twoJ, E_IP_ry=E_IP))
        cross[i] = (dat[:, 0], dat[:, 1]) if len(dat) else (np.array([]), np.array([]))
    df = pd.DataFrame(levels)
    e_ground = df["E_IP_ry"].abs().max()
    df["energy_cm"] = (e_ground - df["E_IP_ry"].abs()) * RY_IN_CM
    return df, cross
 
#@lru_cache 
def crossmatch_to_adf04(adf04_levels_df, other_df, use_parity=True):
    """
    Match `other_df` onto ADF04 levels within groups of identical (2S+1, L, 2J[, parity]) by
    ascending-energy RANK.  Rank-within-symmetry is robust to the large energy offsets of
    uncalibrated theory (nearest-energy matching across the whole list is NOT).  Returns an
    array `other_idx_for_adf04[k]` giving the matched `other` idx for ADF04 level k (or -1).
    """
    def keys(df):
        k = df[["mult", "L", "twoJ"]].astype("Int64").astype(str).agg("_".join, axis=1)
        if use_parity and "parity" in df and df["parity"].notna().all():
            k = k + "_p" + df["parity"].astype(int).astype(str)
        return k
    a = adf04_levels_df.copy(); a["key"] = keys(a)
    b = other_df.copy(); b["key"] = keys(b)
    out = {ai: -1 for ai in a["idx"]}
    dE = {}
    for key, ga in a.groupby("key"):
        gb = b[b["key"] == key].sort_values("energy_cm")
        ga = ga.sort_values("energy_cm")
        for (_, ra), (_, rb) in zip(ga.iterrows(), gb.iterrows()):
            out[ra["idx"]] = int(rb["idx"]); dE[ra["idx"]] = rb["energy_cm"] - ra["energy_cm"]
    return out, dE
 
#@lru_cache
def adf04_levels_dataframe(parsed_adf04):
    """
    ADF04 level dict (from parse_adf04) -> DataFrame with the columns crossmatch needs.
 
    The cross-match key uses SPIN multiplicity (2S+1).  Your parse_adf04 computes it as
    `spin_multiplicity` but only stores `multiplicity` = 2J+1 (the statistical weight).  We
    recover 2S+1 from the stored `ls_term` (built as f"{2S+1}{Lletter}{J}"), so no change to
    parse_adf04 is strictly required -- though adding `'spin_multiplicity': spin_multiplicity`
    to its levels dict would let us read it directly and is recommended.
    """
    rows = []
    for idx, d in parsed_adf04["levels"].items():
        mult = d.get("spin_multiplicity")
        if mult is None and d.get("ls_term"):
            m = re.match(r"(\d+)", d["ls_term"])
            mult = int(m.group(1)) if m else None
        J = d.get("J")
        rows.append(dict(idx=idx, config=d.get("config"), mult=mult, L=d.get("L"),
                         twoJ=int(round(2 * J)) if J is not None else None,
                         energy_cm=d["energy"]))
    df = pd.DataFrame(rows)
    df["parity"] = df["config"].map(lambda c: config_parity(c, LETTERS_STD))
    return df
 
#@lru_cache 
def get_photoionization_cross_sections(states, x3938_path, adf04_parsed,
                                       ip_nist_cm, rescale_to_nist=True):
    """
    Return {state_index: (nu_Hz, sigma_cgs)} for every State that has an x3938 cross section,
    cross-matched onto the ADF04 levels.  Optionally rescale each level's photon-energy axis so
    its threshold lands at (IP_NIST - E_adf04) instead of the theoretical E_IP -- this puts the
    edge where your ADOPTED energies say it should be (the calibration you said the files lack).
    """
    xdf, xcross = parse_x3938(x3938_path)
    adf04_df = adf04_levels_dataframe(adf04_parsed)
    match, _dE = crossmatch_to_adf04(adf04_df, xdf)
    E_adf04_cm = {d_idx: adf04_parsed["levels"][d_idx]["energy"] for d_idx in adf04_parsed["levels"]}
    out = {}
    for state_i, d_idx in enumerate(adf04_parsed["levels"].keys()):
        xi = match.get(d_idx, -1)
        if xi < 0 or len(xcross[xi][0]) == 0:
            continue
        E_ry, sigma_Mb = xcross[xi]
        E_photon = (E_ry * u.Ry).to(u.eV, equivalencies=u.spectral()).value
        if rescale_to_nist:
            thr_theory = E_photon.min()                       # theoretical threshold
            thr_target = (ip_nist_cm - E_adf04_cm[d_idx]) / RY_IN_CM * u.Ry.to(u.eV)
            E_photon = E_photon * (thr_target / thr_theory)   # slide the edge to the adopted one
        nu = (E_photon * u.eV).to(u.Hz, equivalencies=u.spectral()).value
        sigma_cgs = (sigma_Mb * u.Mbarn).to(u.cm**2).value
        out[state_i] = (nu, sigma_cgs)
    return out
 
#@lru_cache
def photoionization_rates_from_sigmas(sigma_dict: dict, spectrum, n_states: int) -> np.ndarray:
    """
    R_i = integral 4*pi * J_nu * sigma_i(nu) / (h nu) d nu, J_nu = spectrum(nu) [erg/s/cm2/Hz/sr].
    Same formula as your Sr/He photoionization; done here once over the pre-tabulated sigmas
    (no per-call file re-reading).  Returns (n_states,) array; unmatched levels -> 0.
    """
    import astropy.units as u
    h = const.h.cgs.value
    rates = np.zeros(n_states)
    for i, (nu, sigma) in sigma_dict.items():
        nu_q = nu * u.Hz
        Jnu = spectrum(nu_q).to("erg/(s cm2 Hz sr)").value
        integrand = 4 * np.pi * (Jnu / (h * nu)) * sigma       # 1/s per Hz
        _trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        rates[i] = _trap(integrand, nu)
    return rates
 
 
# =====================================================================================
# 3. RECOMBINATION from adf09 (DR) / adf48 (RR) -- cross-matched onto ADF04
# =====================================================================================
_LEVEL_RE = re.compile(
    r"^\s*(\d+)\s+(\d+|9999)?\s*([A-Za-z0-9 ]+?)\s+"
    r"\(\s*(\d+)\)\s*(\d+)\(\s*(\d+\.\d)\)\s+([\d.]+)(\*?)")
_PARENT_RE = re.compile(
    r"^\s*(\d+)\s+([A-Za-z0-9 ]+?)\s+\(\s*(\d+)\)\s*(\d+)\(\s*(\d+\.\d)\)\s+([\d.]+)(\*?)")
_FLOATS_RE = re.compile(r"[-+]?\d\.\d+E[+-]\d+")
 
 
def parse_adas_recomb(path: str) -> dict:
    """
    Parse a state-selective ADAS recombination file (adf09 DR; adf48 RR shares the layout).
    Returns parents, levels (calib flag from '*'), temps [K], resolved {parent: (nlvl,nT)},
    and the ALFT totals table.  Validated on your Y_III_II_adf09_DR.txt (796 levels, 13 parents,
    resolved+tail closes to ALFT).  The ILREP/INREP representative tables are alternative
    binnings of the SAME flux (each ~ALFT) and are intentionally not summed into the resolved
    total -- the high-n tail is computed as ALFT - sum(resolved).
    """
    with open(path) as f:
        lines = f.readlines()
    parents_rows, level_rows = [], []
    temps = None
    resolved, rate_records = {}, {}
    totals = None
    section = prti = store = current = None
    subblock = prtf = None
 
    def flush():
        nonlocal current
        if current is not None and store is not None:
            store.append(current)
        current = None
 
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].rstrip("\n"); s = line.strip(); i += 1
        if not s:
            continue
        if "PARENT LEVEL INDEXING" in s: section = "parents"; continue
        if "RESOLVED LEVEL INDEXING" in s: section = "levels"; continue
        if "SHELL INDEXING" in s: section = "nlshell"; continue
        m = re.match(r"^PRTI=\s*(\d+)", s)
        if m:
            flush(); section, prti, subblock = "rates", int(m.group(1)), "resolved"
            store = rate_records.setdefault((prti, "resolved"), []); continue
        m = re.match(r"^PRTF=\s*(\d+)", s)
        if m:
            flush(); prtf = int(m.group(1)); store = None; continue
        if section == "rates" and s in ("ILREP", "INREP"):
            flush(); store = None; continue          # representative tables: skip (see docstring)
        if s.startswith("T(K)"):
            flush(); rows = []
            while i < n:
                nums = _FLOATS_RE.findall(lines[i])
                if not nums:
                    if lines[i].strip().startswith("----"): i += 1; continue
                    break
                rows.append([float(x) for x in nums]); i += 1
            totals = pd.DataFrame(rows)
            totals.columns = ["T"] + [f"parent_{k}" for k in range(1, totals.shape[1])]
            continue
        if section == "parents":
            mm = _PARENT_RE.match(line)
            if mm:
                parents_rows.append(dict(idx=int(mm.group(1)), config=mm.group(2).strip(),
                    mult=int(mm.group(3)), L=int(mm.group(4)),
                    twoJ=int(round(2 * float(mm.group(5)))), energy_cm=float(mm.group(6))))
        elif section == "levels":
            mm = _LEVEL_RE.match(line)
            if mm:
                level_rows.append(dict(idx=int(mm.group(1)), config=mm.group(3).strip(),
                    mult=int(mm.group(4)), L=int(mm.group(5)),
                    twoJ=int(round(2 * float(mm.group(6)))), energy_cm=float(mm.group(7)),
                    calib=(mm.group(8) != "*")))
        elif section == "rates":
            if s.startswith("INDX TE="):
                t1 = [float(x) for x in _FLOATS_RE.findall(s)]
                t2 = [float(x) for x in _FLOATS_RE.findall(lines[i])]; i += 1
                if temps is None: temps = np.array(t1 + t2)
                continue
            if s.startswith("----") or s.startswith("INDX"): continue
            floats = _FLOATS_RE.findall(line); lead = re.match(r"^\s*(\d+)\s", line)
            if lead and floats and store is not None:
                flush(); current = [int(lead.group(1)), [float(x) for x in floats]]
            elif floats and current is not None:
                current[1].extend(float(x) for x in floats)
    flush()
 
    parents = pd.DataFrame(parents_rows); levels = pd.DataFrame(level_rows)
    levels["parity"] = levels["config"].map(lambda c: config_parity(c, LETTERS_ADAS))
    parents["parity"] = parents["config"].map(lambda c: config_parity(c, LETTERS_ADAS))
    nT = len(temps) if temps is not None else 19
 
    # Size the resolved arrays to the largest level index ACTUALLY referenced by a rate row, not to
    # len(levels).  If a resolved-level line failed to parse (bigger/differently-formatted files),
    # len(levels) is short while rate rows still index up to the true NLVL -- indexing arr[idx-1]
    # would then overflow.  Sizing by max index (and NLVL from the header, if present) prevents the
    # crash and preserves every rate coefficient; we warn so a missed level line is visible.
    nlvl_header = None
    for ln in lines[:60]:
        mm = re.search(r"NLVL\s*=\s*(\d+)", ln)
        if mm:
            nlvl_header = int(mm.group(1)); break
    max_idx = max((idx for recs in rate_records.values() for idx, _ in recs), default=0)
    n_lev = max(len(levels), max_idx, nlvl_header or 0)
    if n_lev != len(levels):
        warnings.warn(f"parse_adas_recomb({path}): parsed {len(levels)} resolved level lines but "
                      f"rate rows/header imply {n_lev} levels -- a level line failed to parse. "
                      f"Rate arrays sized to {n_lev} (no data lost); send the file to fix the "
                      f"level regex if you need the extra level(s) matched.")
    for (p, _sub), recs in rate_records.items():
        arr = np.zeros((n_lev, nT))
        for idx, vals in recs:
            arr[idx - 1, :len(vals)] = vals[:nT]
        resolved[p] = arr
    return dict(parents=parents, levels=levels, temps=temps, resolved=resolved, totals=totals)
 
 
def build_recombination(states, recomb_parsed: dict, adf04_parsed: dict, T_electrons_for_parents: float,
                        parent_weighting="boltzmann", tail_policy="ground"):
    """
    Assemble level-resolved recombination coefficients (cm^3/s) into the recombining ion's
    ground+excited manifold, index-aligned to States, PLUS the high-n Rydberg tail.
 
    parent_weighting:
      'boltzmann' -- weight the parent (recombining-ion) levels by their Boltzmann factors at
                     T_electrons_for_parents (your model treats Y III as one lumped species,
                     so the effective alpha into each Y II level is sum_p w_p * alpha_{p->level}).
      'ground'    -- use only parent 1.
    tail_policy (where the ALFT-minus-resolved high-n captures, ~25-28% at 5000 K, are put --
                 they physically cascade down, so they must land SOMEWHERE in the bound system):
      'ground'    -- all tail into the ground state (conservative lower bound on excitation)
      'multiplicity' -- spread over matched levels ∝ g (your Sr shortcut)
      'top'       -- into the highest matched bound level (upper bound on cascade excitation)
 
    Returns dict:
      alpha_levels(logT) -> (n_states,)     state-resolved coefficient
      alpha_tail(logT)   -> scalar          the high-n tail (already folded into alpha_levels
                                            per tail_policy; returned separately for QA)
      match, dE                             cross-match diagnostics
    """
    from scipy.interpolate import interp1d
    temps = recomb_parsed["temps"]
    lev = recomb_parsed["levels"]
    adf04_df = adf04_levels_dataframe(adf04_parsed)
    match, dE = crossmatch_to_adf04(adf04_df, lev)          # adf04 idx -> recomb idx
    state_of_adf04 = {d_idx: i for i, d_idx in enumerate(adf04_parsed["levels"].keys())}
    n_states = len(states.names)
    g = np.asarray(states.multiplicities, float)
 
    # parent Boltzmann weights at the requested temperature
    par = recomb_parsed["parents"]
    if parent_weighting == "boltzmann" and len(par):
        Epar = par["energy_cm"].to_numpy() / RY_IN_CM * u.Ry.to(u.eV)
        gpar = (par["twoJ"].to_numpy() + 1).astype(float)
        kT = (const.k_B * T_electrons_for_parents * u.K).to(u.eV).value
        w = gpar * np.exp(-Epar / kT); w = w / w.sum()
    else:
        w = np.zeros(len(par) if len(par) else 1); w[0] = 1.0
 
    # per-parent, per-level log-log interpolators of alpha(T) restricted to matched levels
    def alpha_levels(logT):
        T = 10**logT
        out = np.zeros(n_states)
        for p_idx, arr in recomb_parsed["resolved"].items():
            wp = w[p_idx - 1] if p_idx - 1 < len(w) else 0.0
            if wp == 0:
                continue
            for d_idx, r_idx in match.items():
                if r_idx < 0:
                    continue
                row = arr[r_idx - 1]
                a = 10**np.interp(logT, np.log10(temps), np.log10(np.where(row > 0, row, 1e-300)))
                out[state_of_adf04[d_idx]] += wp * (a if a > 1e-200 else 0.0)
        # high-n tail = ALFT_total - sum(resolved), Boltzmann-weighted over parents
        tail = alpha_tail(logT)
        if tail_policy == "ground":
            out[0] += tail
        elif tail_policy == "multiplicity":
            out += tail * g / g.sum()
        elif tail_policy == "top":
            out[np.argmax(states.energies.to(u.eV).value)] += tail
        return out
 
    def alpha_tail(logT):
        tot = recomb_parsed["totals"]
        if tot is None:
            return 0.0
        tail = 0.0
        for p_idx, arr in recomb_parsed["resolved"].items():
            wp = w[p_idx - 1] if p_idx - 1 < len(w) else 0.0
            if wp == 0:
                continue
            res_sum = np.array([10**np.interp(logT, np.log10(temps),
                        np.log10(np.where(arr[j] > 0, arr[j], 1e-300))) for j in range(arr.shape[0])])
            res_sum = res_sum[res_sum > 1e-200].sum()
            alft = 10**np.interp(logT, np.log10(tot["T"]),
                        np.log10(tot[f"parent_{p_idx}"].clip(lower=1e-300)))
            tail += wp * max(alft - res_sum, 0.0)
        return tail
 
    return dict(alpha_levels=alpha_levels, alpha_tail=alpha_tail, match=match, dE=dE)
 
 
# =====================================================================================
# 4. HYDROGENIC / QUANTUM-DEFECT photoionization fallback (for levels missing from x3938)
# =====================================================================================
def hydrogenic_cross_section(E_bind_eV, Z_core=2, n_nu=200, nu_max_factor=20.0, gaunt=0.8):
    """
    Kramers photoionization cross section for a level, using the QUANTUM-DEFECT effective
    principal quantum number so NO literal H<->Y orbital mapping is needed.
 
    Physics / justification:
      * The outgoing electron sees the residual core charge Z_core (=2 for Y II -> Y III).
      * The level's binding energy E_bind (= ionization threshold from that level, which you
        HAVE from ADF04 as IP_NIST - E_level) defines an effective quantum number via the
        quantum-defect relation  E_bind = Ry * Z_core^2 / n*^2  ->  n* = Z_core*sqrt(Ry/E_bind).
        n* absorbs the difference between hydrogen and Y II structure -- you do not map orbitals;
        you map the *binding energy*, which is the physically relevant quantity for the far-field
        wavefunction that sets the cross section.
      * Kramers:  sigma(nu) = sigma_thr * (nu_thr/nu)^3  for nu >= nu_thr,
        with sigma_thr ≈ 7.91e-18 * n* / Z_core^2 * gaunt  cm^2  (gaunt~0.8 at threshold).
 
    WHEN THIS IS DEFENSIBLE:
      * HIGH-lying / Rydberg levels: the electron is far from the core, genuinely hydrogenic,
        small quantum defect -> Kramers is good to tens of percent.  This is the right use.
      * SUBDOMINANT low levels: if a level's photoionization contributes negligibly to the total
        (check population x rate), a crude estimate is harmless.
    WHEN IT IS NOT:
      * DOMINANT low-lying valence levels: large quantum defects, autoionizing resonances, and
        Cooper minima make the smooth nu^-3 Kramers shape wrong by factors of a few.  For these
        prefer borrowing a real x3938 cross section from a same-symmetry neighbour (same active-
        electron l, nearest threshold) and sliding its edge to this level's threshold -- see
        borrow_neighbour_cross_section below.  Only fall back to hydrogenic if no neighbour exists,
        and flag it.
 
    Returns (nu_Hz, sigma_cgs).
    """
    Ry_eV = 13.605693
    nstar = Z_core * np.sqrt(Ry_eV / E_bind_eV)
    nu_thr = (E_bind_eV * u.eV).to(u.Hz, equivalencies=u.spectral()).value
    sigma_thr = 7.91e-18 * nstar / Z_core**2 * gaunt          # cm^2
    nu = np.linspace(nu_thr, nu_thr * nu_max_factor, n_nu)
    sigma = sigma_thr * (nu_thr / nu)**3
    return nu, sigma
 
 
def borrow_neighbour_cross_section(sigma_dict, states, adf04_parsed, target_state_i,
                                   ip_nist_cm):
    """
    For an unmatched level, borrow the x3938 cross section of the nearest ALREADY-MATCHED level
    that shares the active-electron orbital angular momentum L, and slide its threshold to the
    target's adopted (ADF04) binding energy.  Better than hydrogenic for low-lying levels because
    it keeps the real resonance/Cooper-minimum structure of a chemically similar level.
    Returns (nu_Hz, sigma_cgs) or None if no same-L matched neighbour exists.
    """
    lev = list(adf04_parsed["levels"].values())
    L_target = lev[target_state_i].get("L")
    E_target = lev[target_state_i]["energy"]
    thr_target = (ip_nist_cm - E_target) / RY_IN_CM * u.Ry.to(u.eV)
    best, best_dE = None, np.inf
    for j in sigma_dict:
        if lev[j].get("L") != L_target:
            continue
        dE = abs(lev[j]["energy"] - E_target)
        if dE < best_dE:
            best, best_dE = j, dE
    if best is None:
        return None
    nu, sigma = sigma_dict[best]
    E = (nu * u.Hz).to(u.eV, equivalencies=u.spectral()).value
    E_scaled = E * (thr_target / E.min())          # slide edge to target threshold
    nu_new = (E_scaled * u.eV).to(u.Hz, equivalencies=u.spectral()).value
    return nu_new, sigma
 
 
def valence_tuple(config_str: str, letters: str = LETTERS_STD) -> tuple | None:
    """
    Normalized, closed-shell-stripped valence configuration as a hashable tuple, e.g.
    '4s24p65s4d' -> ((4,2,1),(5,0,1))  and  '4D1 5S1' (letters=LETTERS_ADAS) -> ((4,2,1),(5,0,1)).
    Uses parse_config_shells so the occupancy/next-n digit-run ambiguity ('4d15s1') is resolved
    correctly.  This is the value to store on a Level for cross-structure config matching.
    """
    sh = parse_config_shells(config_str, letters)
    if not sh:
        return None
    return tuple(sorted((n, l, occ) for n, l, occ in sh if occ != 4 * l + 2))
 
 
# =====================================================================================
# 5. photoionization rates via the ener_Y1.dat bridge (robust: x3938 block i -> ener row i)
# =====================================================================================
def parse_ener_file(path: str) -> list:
    """
    Parse ener_Y1.dat / ener_Y2.dat: one row per level, indexed in the SAME order as the x3938
    blocks, carrying (Configuration, Term, J, parity, NIST energy).  Config/Term appear only on the
    first row of each group, so forward-fill.  Returns list of dicts with keys
    idx, mult(2S+1), L, twoJ, parity, energy_cm, config.
    """
    import re
    L_of = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6}
    rows, cfg, term = [], None, None
    started = False
    for ln in open(path):
        if ln.strip().startswith("i Configuration"):
            started = True; continue
        if not started or not ln.strip():
            continue
        m = re.match(r"\s*(\d+)\s+([A-Za-z0-9.]+\s+)?([1-9][A-Za-z]o?\s+)?(\d+)\s+(even|odd)\s+[\d.]+\s+[\d.-]+\s+([\d.]+)", ln)
        if not m:
            continue
        idx = int(m.group(1))
        if m.group(2): cfg = m.group(2).strip()
        if m.group(3): term = m.group(3).strip()
        J = int(m.group(4)); parity = 1 if m.group(5) == "odd" else 0
        nist = float(m.group(6))
        rows.append(dict(idx=idx, mult=int(term[0]), L=L_of[term[1]], twoJ=2 * J,
                         parity=parity, energy_cm=nist, config=cfg))
    return rows
 

# TODO: this adf04_parsed dict makes it unhashable, so @lru_cache doesn't work.
#@lru_cache 
def get_photoionization_rates_Y(states, adf04_parsed: dict, x3938_path: str, ener_path: str, spectrum) -> np.ndarray:
    """
    (n_bound,) photoionization rate array [1/s], index-aligned to `states`, built by:
      x3938 block i  --(same index)-->  ener_Y1 row i  --(config+term+J)-->  ADF04/States level.
    This uses the NIST-calibrated config/term from ener_Y1 as the bridge, so it does NOT rely on the
    fragile energy-rank matching of the uncalibrated x3938 DARC energies.  Cross sections are
    threshold-rescaled to the adopted (ADF04) binding energy, then integrated against `spectrum`.
    Requires x3938.dat (not tested here without that file).
    """
    _, xcross = parse_x3938(x3938_path)                    # {block_index: (E_ry, sigma_Mb)}
    ener = parse_ener_file(ener_path)                      # row i carries config/term/J
 
    # lookup: (2S+1, L, 2J, parity, valence) -> ADF04/State index.  Within one ion this key is
    # unique (config disambiguates the many-per-symmetry groups), so no ranking/matching needed.
    def keyof(mult, L, twoJ, parity, cfg):
        return (int(mult), int(L), int(twoJ), int(parity), valence_tuple(cfg, LETTERS_STD))
    state_of, E_state = {}, {}
    for i, d in enumerate(adf04_parsed["levels"].values()):
        cfg = d.get("config")
        mult = d.get("spin_multiplicity") or int(re.match(r"(\d+)", d.get("ls_term", "1")).group(1))
        state_of[keyof(mult, d["L"], round(2 * d["J"]), config_parity(cfg) or 0, cfg)] = i
        E_state[i] = d["energy"]
 
    ip_cm = adf04_parsed.get("ip_cm", 98590.0)
    sigma_dict = {}
    for r in ener:
        state_i = state_of.get(keyof(r["mult"], r["L"], r["twoJ"], r["parity"], r["config"]))
        blk = r["idx"]
        if state_i is None or blk not in xcross or len(xcross[blk][0]) == 0:
            continue
        E_ry, sigma_Mb = xcross[blk]
        E_ev = (E_ry * u.Ry).to(u.eV, equivalencies=u.spectral()).value
        thr_target = (ip_cm - E_state[state_i]) / RY_IN_CM * u.Ry.to(u.eV)  # adopted (ADF04) threshold
        E_ev = E_ev * (thr_target / E_ev.min())
        nu = (E_ev * u.eV).to(u.Hz, equivalencies=u.spectral()).value
        sigma_dict[state_i] = (nu, (sigma_Mb * u.Mbarn).to(u.cm**2).value)
    return photoionization_rates_from_sigmas(sigma_dict, spectrum, len(states.names))
 
 
# =====================================================================================
# 6. concise recombination loader -- one loop over the config, DR+RR combined
# =====================================================================================
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
_ROMAN_INV = {v: k for k, v in _ROMAN.items()}
 
def _stage_below(name: str) -> str:
    el, deg = name.split()
    return f"{el} {_ROMAN_INV[_ROMAN[deg] - 1]}"
 
def alft_total(recomb_parsed: dict, T_parents: float):
    """
    Return a callable(logT: float) -> float giving the TOTAL recombination coefficient [cm^3/s]
    into a LUMPED ion (Boltzmann-averaged over the recombining ion's parent levels).
 
    Prefers the file's ALFT totals table (which includes the high-n Rydberg tail).  If that block
    was not found -- recomb_parsed["totals"] is None, which happens for adf48/RR files that format
    or omit it -- it falls back to the sum over the resolved final levels.  That fallback is correct
    except it OMITS the high-n tail (~25% at 5000 K), so it warns once.  This is exactly the branch
    your 'NoneType' crash was hitting: alft_total assumed totals was always present.
    """
    par = recomb_parsed["parents"]
    Epar = par["energy_cm"].to_numpy() / RY_IN_CM * u.Ry.to(u.eV)
    gpar = (par["twoJ"].to_numpy() + 1).astype(float)
    kT = (const.k_B * T_parents * u.K).to(u.eV).value
    w = gpar * np.exp(-Epar / kT); w = w / w.sum()
    tot, temps = recomb_parsed["totals"], recomb_parsed["temps"]
 
    if tot is not None:                                   # preferred: ALFT (includes high-n tail)
        def a(logT: float) -> float:
            return sum((w[p - 1] if p - 1 < len(w) else 0.0) *
                       10**np.interp(logT, np.log10(tot["T"]), np.log10(tot[f"parent_{p}"].clip(lower=1e-300)))
                       for p in recomb_parsed["resolved"])
        return a
 
    warnings.warn("alft_total: no ALFT totals block in this recombination file; using the sum over "
                  "resolved final levels (high-n Rydberg tail omitted, ~25%). Send the file if you "
                  "want the tail parsed.")
    def a(logT: float) -> float:                          # fallback: sum over resolved final levels
        s = 0.0
        for p, arr in recomb_parsed["resolved"].items():
            wp = w[p - 1] if p - 1 < len(w) else 0.0
            if wp == 0:
                continue
            s += wp * sum(10**np.interp(logT, np.log10(temps),
                          np.log10(np.where(arr[j] > 0, arr[j], 1e-300))) for j in range(arr.shape[0]))
        return s
    return a

#@lru_cache 
def load_recombination(states, adf04_parsed: dict, recomb_config: dict, T_parents: float, tail_policy: str = "ground") -> dict:
    """
    Build the coeffs dict {(upper_ion, lower_ion): alpha(logT)} for RecombinationProcess in ONE loop,
    replacing the six repeated parse_adas_recomb calls.
 
    recomb_config : {recombining_ion: {'DR': path, 'RR': path}}  where recombining_ion is the UPPER
                    stage (e.g. 'Y III' = Y III recombining down to Y II).  DR and RR are summed.
    For the step whose LOWER stage is your resolved primary (Y III -> Y II) you get a per-level
    array; every other (lumped) step gets a scalar total.  Missing DR or RR is simply skipped.
    """
    coeffs = {}
    for upper, files in recomb_config.items():
        lower = _stage_below(upper)
        parts = [parse_adas_recomb(files[k]) for k in ("DR", "RR") if k in files]
        if not parts:
            continue
        if lower == states.primary_species:                    # resolved target: per-level
            builders = [build_recombination(states, p, adf04_parsed, T_parents,
                                            tail_policy=tail_policy)["alpha_levels"] for p in parts]
            coeffs[(upper, lower)] = lambda logT, bs=builders: sum(b(logT) for b in bs)
        else:                                                  # lumped target: scalar total
            totals = [alft_total(p, T_parents) for p in parts]
            coeffs[(upper, lower)] = lambda logT, ts=totals: sum(t(logT) for t in ts)
    return coeffs


_LSYM = "SPDFGHIKLMNO"

def latex_level_name(name: str, core: str = "", with_parity: bool = True) -> str:
    r"""
    Convert a level name like '4s24p65s4d 3D2' into a LaTeX display string, e.g.
        r'$4s^{2}\,4p^{6}\,5s\,4d\ ^{3}\!D_{2}$'
 
    name        : '<config> <term>', e.g. '4s24p64d5p 3F2'  (term = 2S+1, L letter, J).
    core        : optional closed-core prefix to hide, e.g. core='4s24p6' -> shows just '5s4d'.
                  Parity is still computed from the FULL config, so the odd-parity circle is right.
    with_parity : if True, add a ^{\circ} to odd-parity terms (computed from the configuration).
 
    Uses parse_config_shells so the occupancy/next-n digit-run ambiguity ('5s4d' != 5s^4) is
    handled correctly.
    """
    config, term = name.split(" ", 1)
    parity = config_parity(config, LETTERS_STD)          # from the FULL config
    disp = config[len(core):] if core and config.startswith(core) else config
 
    # configuration -> "4s^{2}\,4p^{6}\,5s\,4d"  (occupancy 1 is left implicit)
    shells = parse_config_shells(disp, LETTERS_STD)      # [(n, l, occ), ...]
    cfg_tex = r"\,".join(f"{n}{_LSYM[l].lower()}" + (f"^{{{occ}}}" if occ > 1 else "")
                         for n, l, occ in shells)
 
    # term "3D2" -> 2S+1 = 3, L = D, J = 2  (J may be multi-digit or a fraction like 3/2)
    m = re.match(r"(\d+)([A-Za-z])(.*)", term)
    mult, L, J = m.group(1), m.group(2).upper(), m.group(3)
    circ = r"^{\circ}" if (with_parity and parity) else ""
    return rf"${cfg_tex}\ ^{{{mult}}}\!{L}{circ}_{{{J}}}$"
 
 
def latex_level_names(names, **kw) -> list:
    """Vectorized: list[str] -> list[str] of LaTeX names."""
    return [latex_level_name(n, **kw) for n in names]
 
 
if __name__ == "__main__":
    data = parse_adf04(ATOMIC_DATA_CONFIG['Y']['levels']['file_path']['Y II'])
    A_matrix = parse_A_table_from_adf(data)
    energies, multiplicites, names = parse_energy_levels_adf(data)

# =====================================================================================
# MOOG line lists (e.g. linemake) -> replace adf04 A-values where a line is available
# =====================================================================================
def air_to_vac_AA(lam_air):
    """Air -> vacuum wavelength [A] (Morton 2000 / VALD formula), valid > 2000 A."""
    lam_air = np.asarray(lam_air, float)
    s2 = (1e4 / lam_air) ** 2
    n = 1 + 8.336624212083e-5 + 2.408926869968e-2 / (1.301065924522e2 - s2) + 1.599740894897e-4 / (3.892568793293e1 - s2)
    return lam_air * n

def read_moog_linelist(path):
    """MOOG/linemake list: wavelength [A, air], species (39.1), EP [eV], log gf, (ref).  Returns DataFrame."""
    rows = []
    for ln in open(path):
        p = ln.split()
        if len(p) < 4:
            continue
        try:
            rows.append(dict(lam_air=float(p[0]), species=float(p[1]), EP=float(p[2]), loggf=float(p[3]),
                             ref=p[4] if len(p) > 4 else ""))
        except ValueError:
            continue
    return pd.DataFrame(rows)

def override_A_with_moog(A_table, adf04_parsed, moog_path, tol_cm=3.0, verbose=True):
    """
    Return (A_new, report).  A_table[l, u] is the adf04 convention (lower, upper).  For each MOOG line the
    lower level is matched by EP and the upper level by EP + sigma_vac (both within tol_cm cm^-1 of the
    NIST-calibrated adf04 energies); A_ul = 0.667025e16 * gf / (g_u * lambda_vac[A]^2).
    Lines that do not match uniquely are left at the adf04 value (and listed in the report).
    """
    E = np.array([v["energy"] for v in adf04_parsed["levels"].values()])
    g = np.array([v["multiplicity"] for v in adf04_parsed["levels"].values()])
    names = [v.get("pretty_name") for v in adf04_parsed["levels"].values()]
    ev_to_cm = 8065.54429
    ll = read_moog_linelist(moog_path)
    A_new = np.array(A_table, float).copy()
    report = []
    for _, r in ll.iterrows():
        lam_vac = float(air_to_vac_AA(r.lam_air))
        E_lo = r.EP * ev_to_cm
        E_up = E_lo + 1e8 / lam_vac
        lo = np.where(np.abs(E - E_lo) < max(tol_cm, 0.0011 * ev_to_cm))[0]   # EP given to 1 meV
        up = np.where(np.abs(E - E_up) < max(tol_cm, 0.0011 * ev_to_cm))[0]
        # resolve EP ambiguity with the transition energy, which is precise
        pairs = [(i, j) for i in lo for j in up if abs((E[j] - E[i]) - 1e8 / lam_vac) < tol_cm]
        if len(pairs) != 1:
            report.append(dict(lam_air=r.lam_air, loggf=r.loggf, status=f"no unique match ({len(pairs)})"))
            continue
        i, j = pairs[0]
        A_bie = 0.667025e16 * 10 ** r.loggf / (g[j] * lam_vac ** 2)
        report.append(dict(lam_air=r.lam_air, lam_vac=lam_vac, lower=names[i], upper=names[j], loggf=r.loggf,
                           A_adf04=A_new[i, j], A_moog=A_bie, ratio=A_bie / A_new[i, j] if A_new[i, j] > 0 else np.inf,
                           status="replaced"))
        A_new[i, j] = A_bie
    rep = pd.DataFrame(report)
    if verbose:
        n = (rep.status == "replaced").sum() if len(rep) else 0
        print(f"[override_A_with_moog] {moog_path}: replaced {n}/{len(ll)} A-values")
    return A_new, rep

from functools import lru_cache, partial
from fractions import Fraction
from collections import deque
from io import StringIO
from scipy.interpolate import interp1d

import numpy as np
import pandas as pd
import re
import os
import subprocess
import astropy.units as u
import astropy.constants as const
import matplotlib.pyplot as plt


def tail(file_path, n):
    """
    Reads the last 'n' lines of file 'file_path' and returns it
    in a single string.
    """
    with open(file_path, 'r') as f:
        return ''.join(deque(f, maxlen=n))

@lru_cache
def get_collisional_ionization_rates_strontium(states, T_e):
    """
    Thermal electron-impact ionization rates provided by Connor Ballance from Distorted Wave - Configuration Average approach
    for Sr II -> III
    """
    dir_path = './atomic_data/collisions/SrII_collisional_ionization/'
    # the cross sections are configuration-resolved, not J-resolved. So I'll assume the same cross section
    # for 4d 2D_{3/2} and 4d 2D_{5/2}, etc.

    # the file names are "caxout.5s" etc. for "5s" configuration
    cross_section_files = {f.split(".")[1]: f 
                           for f in os.listdir(dir_path)
                             if f.startswith("caxout")}
    # NIST Sr II -> Sr III ionization limit [eV]
    srII_IE_ground = (88965.18 / u.cm).to(u.eV, equivalencies=u.spectral())
    T_e = T_e * u.K # assign unit to electron temperature
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    def get_cross_section_for_config(configuration, threshold_ev):
        # the cross sections are in the last 38 lines of the file
        relevant_contents = tail(dir_path + cross_section_files[configuration], n=38).split("\n")
        # these are in two parts
        low_energy_subset = relevant_contents[1:15]
        high_energy_subset = relevant_contents[19:-1] # last line is empty

        # define a method that can extract numbers from these lines
        def parse(line):
            nums = re.findall(r"[0-9.]+(?:[DE][+-]?[0-9]+)?", line)
            # nums -> ['1.02', '1.1894D+01', '1.1022D+01', '7.913']
            u_val, sgfit, sg = nums[0], nums[1], nums[2]
            return float(u_val), float(sgfit.replace("D","E")), float(sg.replace("D","E"))
        
        # now parse them; the low energy and high energy have different formats
        low_energy_df = pd.DataFrame([parse(line) for line in low_energy_subset],
                                     columns=['E[IE]', 'sigma_fit', 'sigma'])
        # E[IE] is in units of that level's ionization energy
        high_energy_df = pd.DataFrame([parse(line) for line in high_energy_subset],
                                      columns=['E[IE]', 'E[eV]', 'sigma'])
        # 'sigma' is in Mega barns; keep only the low-energy grid where they overlap
        high_energy_filtered = high_energy_df[~high_energy_df['E[IE]'].isin(low_energy_df['E[IE]'])]

        cross_sections_df = pd.concat([low_energy_df, high_energy_filtered], ignore_index=True).sort_values('E[IE]')

        u_grid = np.concatenate([[1.0], cross_sections_df['E[IE]'].to_numpy()])
        sig_mb = np.concatenate([[0.0], cross_sections_df['sigma'].to_numpy()])
        energy_grid = u_grid * threshold_ev
        cross_section = sig_mb * u.Mbarn
        return energy_grid, cross_section

    def get_lotz_cross_section(threshold_ev):
        """Lotz (1968) fallback for higher-lying Sr II levels without a Ballance caxout file."""
        th_val = threshold_ev.to(u.eV).value
        e_vals = th_val * np.geomspace(1.0, 100.0, 200)
        sig_cm2 = 4.5e-14 * np.log(e_vals / th_val) / (e_vals * th_val)
        return e_vals * u.eV, (sig_cm2 * u.cm**2).to(u.Mbarn)
    
    # in the nomenclature I've done for state names
    configurations = [name.split(' ')[0] for name in states.names]
    rate_matrix = np.zeros((len(states.all_names), len(states.all_names)))
    i = states.all_names.index("Sr III")
    for j in range(len(states.names)):
        level_threshold = srII_IE_ground - states.energies[j].to(u.eV)
        if configurations[j] in cross_section_files:
            energy_grid, cross_sections = get_cross_section_for_config(configurations[j], level_threshold)
        else:
            energy_grid, cross_sections = get_lotz_cross_section(level_threshold)
        v_grid = np.sqrt(2 * energy_grid / const.m_e)
        electron_vel_distrib = (const.m_e / (2 * np.pi * const.k_B * T_e))**(3/2) \
                               * 4 * np.pi * v_grid**2 \
                               * np.exp(-const.m_e * v_grid**2 / (2 * const.k_B * T_e))
        integrand = electron_vel_distrib * v_grid * cross_sections
        rate = trapz_fn(integrand.cgs.value, v_grid.cgs.value)
        rate_matrix[i, j] = rate
    return rate_matrix

# bad code by Aayush
@lru_cache
def get_collision_rates_mulholland(states, T_e):
    path = './atomic_data/Mulholland_supplemental_files/srii_lpm_qub.adf04'
    # table has a convenient two-digit (j,i) index
    dat = pd.read_csv(path, sep='\s+', skiprows=27, skipfooter=28, index_col=[0,1], engine='python')
    # skip the first row with A-value and last row with infinite temperature estimates;
    # that goes beyond our needs anyways
    temp_cols = dat.columns[1:-1] # keep this var for easy access later
    temp_grid = temp_cols.str.replace('+', 'E+').str.replace('-','E-') \
                    .to_numpy(dtype=float) # table was formatted as 1.00+03 instead of 1.00+E03
    # for a maxwellian temp distribution, \Upsilon_ij = \Upsilon_ji
    # ADAS adf04 indexes transitions as (upper, lower), so always look up (max, min)
    upsilon_ij_grid = lambda i, j: dat.loc[max(i, j), min(i, j)][temp_cols].apply(lambda x: x.replace('+', 'E+').replace('-', 'E-')).to_numpy(dtype=float)
    # for a given temperature T
    upsilon_ij = lambda i, j: np.interp(T_e, temp_grid, upsilon_ij_grid(i, j))

    # nested method, just for readability's sake
    def fill_coeff_matrix():
        coeff_matrix = np.zeros(shape=(len(states.all_names), len(states.all_names)))
        config, term, J = np.array([name.split(' ') for name in states.names]).T
        # in the mulholland table the parity isn't mentioned; but it's okay for Sr it doesn't matter
        names_without_parity = [name.replace('*', '') for name in states.names]
        m24_states = pd.read_csv(path, sep='\s+', skiprows=1, nrows=24, # they calculated values for 24 states
                                    names=['Index', 'State Label', 'Term Digits', 'Energy (Round)'])
        full_names_m24 = []
        for i in range(len(m24_states)):
            label = m24_states.iloc[i]['State Label']
            config, term = label.split('(') # e.g. 5s(2S) -> ['5s', '2S)']
            term = term[:-1] # get rid of the ')'
            # and the J values
            J = str(Fraction(m24_states.iloc[i]['Term Digits'].split('(')[-1][:-1]))
            full_names_m24.append(' '.join([config, term, J]))
        
        ## now compute what the coefficients should be
        T = T_e * u.K
        g = lambda name: states.multiplicities[names_without_parity.index(name)]
        # use the energies from the loaded NIST levels, instead of M24 table
        E = lambda name: states.energies[names_without_parity.index(name)] #* u.eV
        # The states in Mulholland's tables are labelled (j,i) in a certain order
        get_m24_idx = lambda name: full_names_m24.index(name)
        for ii, init in enumerate(names_without_parity):
            for jj, final in enumerate(names_without_parity):
                # i, j are indices in the M24 table and NOT the order of loaded NIST levels
                i = get_m24_idx(init) + 1
                j = get_m24_idx(final) + 1
                #print(f'{ii}, {jj}')
                if jj > ii:
                    #print(f'Filling value for {ii}, {jj} [{init}->{final}]; {j}->{i}')
                    #print(f'Found {upsilon_ij(i,j)} for (j,i) -> ({j},{i}) for T_e={T_e}')
                    #exit()
                    del_E = E(final) - E(init) # should already be in eV
                    coeff_matrix[jj, ii] = 8.63E-6/(g(init)*T**0.5).value \
                                    * upsilon_ij(i, j) \
                                    * np.exp(-del_E/(const.k_B * T))
                    coeff_matrix[ii, jj] = g(init)/g(final) \
                                     * np.exp(del_E/(const.k_B * T)) \
                                     * coeff_matrix[jj, ii]
        return coeff_matrix
    return fill_coeff_matrix()

# the important thing is, the collision A-value matrix you construct should be the same size and have elements
# in the order that will be used for bound-bound transitions.
# NOTE: make sure that all rates were assigned, if not: throw a warning/error

@lru_cache
def read_effective_collision_strengths_table():
    data = pd.read_csv("atomic data/Transition_rates.csv", delimiter=";")

    # The data is formatted wierdly, and we need to transform columns as such:
    # The first column "Transition" has some rows like "XXX-YYY" followed by lines with only "YYY" (ie implying XXX-YYY)
    # We need to transform this to a column "with XXX" and a column "to YYY"

    # we do this by splitting the column into two columns, and then filling the empty cells with the previous
    # non-empty cell. This is done with the following code:
    # All other columns are numbers formatted as eg "1.75", "9.52-2", "4.54+" or "1.75-2" which we want to 
    # interpret as "1.75", "9.52e-2", "4.54e+2" and "1.75e-2" respectively

    for column in data.columns[1:]:
        new_data = []
        for element in data[column]:
            element = element.replace("¹","1")
            element = element.replace("'","1")
            element = element.replace(",",".")
            parts = re.match("(\d\.\d\d)(.*)", element).groups()
            if parts[1] == "":
                parts = (parts[0],"+1")
            if parts[1] in ["+", "-"]:
                parts = (parts[0],parts[1] + "1")
            new_data.append(float(parts[0] + "e" + parts[1]))
        data[column] = np.array(new_data)
    data["Transition"] = data["Transition"].str.split("-")
    state_1 = data["Transition"].apply(lambda x: x[0] if len(x) == 1 else x[1])
    state_2 = data["Transition"].apply(lambda x: np.nan if len(x) == 1 else x[0])
    state_2 = state_2.ffill()
    species = list(np.union1d(state_1, state_2))
    collision_coefficients = np.zeros((len(species),len(species), len(data.columns[1:])))
    for row, i, j in zip(range(data.shape[0]), state_1, state_2):
        row_data = data.iloc[row, 1:].to_numpy(dtype=float)
        collision_coefficients[species.index(i), species.index(j), :] = row_data
        collision_coefficients[species.index(j), species.index(i), :] = row_data
    return collision_coefficients, species, data.columns[1:].str.replace(" ", "").to_numpy(dtype=float)

# rewrites the columns and rows to be in the order of the state_list, and inserts zeros for missing values (if any)
# in return for a warning
@lru_cache
def get_effective_collision_strengths_table_Kington(state_list):
    gamma_table, species, temperatures = read_effective_collision_strengths_table()
    missing_states = np.setdiff1d(state_list, species)
    if len(missing_states) > 0:
        print("Warning: missing states in collision table: ", missing_states)
        print("Inserting ones for missing states")
        padded_gamma_table = np.ones([gamma_table.shape[0] + len(missing_states)]*2 + [len(temperatures)])
        padded_gamma_table[:gamma_table.shape[0], :gamma_table.shape[1], :] = gamma_table
        gamma_table = padded_gamma_table
        species = species + list(missing_states)
    state_indices = [species.index(state) for state in state_list]
    return gamma_table[state_indices, :, :][:, state_indices, :], temperatures

@lru_cache
def get_sigmas(states):
    get_E = lambda name: states.energies[states.names.index(name)]
    get_g = lambda name: states.multiplicities[states.names.index(name)]
    def get_cross_sections(filename, fit_function):
        table = pd.read_csv(filename, skiprows=6, skipfooter=5, engine="python", sep="\s+", index_col=[0,1], header=None, skip_blank_lines=True)
        clamped_fit_function = lambda E, A, i, f: np.where(E>get_E(f) - get_E(i), fit_function(E/(get_E(f) - get_E(i)), A), 0) * np.pi * const.a0**2 * u.Ry / (get_g(i) * E)
        return {(i,f): partial(clamped_fit_function, A=A, i = i, f=f) for (i,f), A in table.T.to_dict("list").items()}

    # Load all transitions as a dictionary (lower, upper) : crossection(E)
    return get_cross_sections("atomic data/dipole-allowed.csv",    lambda x, A: (A[0]*np.log(x) + A[1] + A[2]/x + A[3]/x**2 + A[4]/x**3)*(x+1)/(x+A[5]))\
         | get_cross_sections("atomic data/dipole-forbidden.csv", lambda x, A: (A[0] + A[1]/x + A[2]/x**2 + A[3]/x**3)*(x**2)/(x**2+A[4]))\
         | get_cross_sections("atomic data/spin-forbidden.csv",   lambda x, A: (A[0] + A[1]/x + A[2]/x**2 + A[3]/x**3)*(1)/(x**2+A[4]))


@lru_cache
def get_collision_rates_Ralchenko(states, T):
    T = T * u.K
    T_ev = T.to(u.eV, equivalencies=u.temperature_energy())

    get_E = lambda name: states.energies[states.names.index(name)]
    get_g = lambda name: states.multiplicities[states.names.index(name)]

    electron_v_distibution = lambda v: (const.m_e /(2*np.pi*const.k_B * T))**(3/2) * 4* np.pi * v**2 * np.exp(-const.m_e * v**2 /(2*const.k_B * T))
    sigmas = get_sigmas(states)
    v_to_E = lambda v: 1/2 * const.m_e * v**2
    integrand = lambda v, sigma: electron_v_distibution(v) * v * sigma(v_to_E(v))
    rate_matrix = np.zeros((len(states.all_names), len(states.all_names)))
    for (lower,upper), sigma in sigmas.items(): 
        if lower not in states.names or upper not in states.names:
            continue
        # calculate excitations rates:
        lower_index = states.names.index(lower)
        upper_index = states.names.index(upper)
        w_ratio =  get_g(lower) / get_g(upper)
        delta_E = get_E(lower)- get_E(upper)

        E_range = np.geomspace(-delta_E.to(u.eV).value, T_ev.value*1e2, 1000) * u.eV
        v_range = np.sqrt(2*E_range/const.m_e)
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        rate = _trapz(integrand(v_range, sigma), v_range).cgs.value
        rate_matrix[upper_index, lower_index] = rate
        # then canculate inverse deexcitation rates
        # Easier to come down if lower multiplicity is higher, and if the energy difference greater
        rate_matrix[lower_index, upper_index] = rate * w_ratio * np.exp(-(delta_E/(const.k_B* T)).cgs.value)
    return rate_matrix
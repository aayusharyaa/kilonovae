from dataclasses import dataclass
from fractions import Fraction
from functools import cache

# for regex expressions
import re
import astropy.units as u
# for reading HTML
#import lxml
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import roman  # to convert strings like 'Sr3+' -> 'Sr IV'
import astropy.constants as cst
from astropy.units.quantity import Quantity
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from NLTE.NLTE_model import States

# personal preferences for figure font etc.
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Serif'],
    'font.size': 13,
    'figure.dpi': 150
})

@dataclass
class EnergyLevel:
    energy: Quantity
    valence_configuration: str
    term: str
    full_configuration: str
    J: str # fraction string (e.g. "1/2")
    n: int
    orbital: 'str'

@dataclass
class RadiativeLine:
    level_init: EnergyLevel
    level_final: EnergyLevel
    A_ki: float # the Einstein coefficient for spontaneous emission


@dataclass
class Atom:
    species: str # e.g. 'Sr'
    ionization_state: int # e.g. +1
    levels: iter
    radiative_lines: iter

    def __str__(self):
        """
        NOTE: This doesn't handle negatively charged ions. So careful while using it for H-
        """
        return self.species + ' ' + roman.toRoman(self.ionization_state)


def add_multiplicity_column(line_data):
    """I forgot to request multiplicities and one day when I wanted to use it,
    the web form wasn't working anymore. I thought g_i = 2*J_i + 1 is easy to calculate

    Args:
        line_data (Pandas Dataframe):
    """
    # in the .csv the J values are in fraction strings, e.g. '3/2' not floats
    J_i_floats = np.array([float(Fraction(line_data.iloc[i]['J_i'])) for i in range(len(line_data))])
    J_k_floats = np.array([float(Fraction(line_data.iloc[i]['J_k'])) for i in range(len(line_data))])

    g_i = 2*J_i_floats + 1
    g_k = 2*J_k_floats + 1

    line_data['g_i'] = g_i.astype(int)
    line_data['g_k'] = g_k.astype(int)


def add_TeX_names(df, outer_only=True):
    # use a regex expression to split 2P* into '2', 'P', '*'
    outer_conf = df['Configuration'].apply(lambda x: x.split('.')[1])
    df[['Spin Multiplicity', 'L', "Parity"]] = df['Term'].str.extract("(\d+)(\w+)(\*)")
    df['Parity'] = df['Parity'].str.replace('*', 'o')
    
    df['TeX Name'] = [
            f'{conf} ^{spin}{L}^{parity}_{{{j}}}'
            for (conf, spin, L, parity, j) in 
                zip(outer_conf,
                      df['Spin Multiplicity'],
                    df['L'],
                     df['Parity'],
                     df['J'])
          ]

    return df['TeX Name']

@cache
def loadEnergyLevelsNIST(file_path: str, new_format=False):
    level_data = pd.read_csv(file_path, sep='\t')
    # NOTE: NaN values should be handled carefully; here I've only dropped based on energy
    level_data.dropna(subset=['Level (cm-1)'], inplace=True)
    missing_j = level_data[level_data['J'].isna()]
    for _, row in missing_j.iterrows():
        print("WARNING! Skipping level due to unassigned J and multiplicity")
        print("Levels from: ", file_path)
        print(row)
    level_data.dropna(subset=['J'], inplace=True)
    #levels_cm = level_data['Level (cm-1)'] / u.cm
    loaded_levels = []
    for _, level_ in level_data.iterrows():
        if level_['Configuration'] is np.nan:
            config = valence_config = ''
        elif 'Limit' in level_['Term']: 
            config = valence_config = 'Ionization Limit'
        else:
            config = level_['Configuration']
            #print(config)
            if config is np.nan:
                config = ''
                valence_config = ''
            elif len(config.split('.')) > 1:
                valence_config = config.split('.')[1]
            else:
                valence_config = config
            n = re.split('[a-z]', valence_config)
            orbital = re.match('[a-z]', valence_config)
            #J = float(Fraction(level_['J']))
            #print(f"For configuration {level_['Configuration']}, taking n={n}, orbital: {orbital}. valence_config:{valence_config}")

        energy_level = EnergyLevel(energy=level_['Level (cm-1)'] / u.cm,
                                valence_configuration=valence_config,
                                full_configuration=config.replace('.',''),
                                term = level_['Term'],
                                J = level_['J'],
                                # take 4p6.5s
                                n = n,
                                orbital = orbital)
        loaded_levels.append(energy_level)
    if new_format == True:
        return loaded_levels
    return level_data


def load_bound_states_NIST(file_path, MAX_ENERGY_LEVEL=None):
    """
    Loads NIST energy levels, and discards the ionization limit entry
    """
    levels = loadEnergyLevelsNIST(file_path)
    ionization_limit = levels[levels['Term'] =='Limit'] # entry for ionization limit
    levels.drop(ionization_limit.index, inplace=True)
    if MAX_ENERGY_LEVEL is not None:
        # drop all energy levels above a certain energy threshold for now
        return levels[levels['Level (cm-1)'] < MAX_ENERGY_LEVEL]
    else:
        return levels


def loadRadiativeTransitionsNIST(file_path: str, drop_without_Aki=False, sep='\t'):
    line_data = pd.read_csv(file_path, sep=sep)
    # drop line data with no A values
    if drop_without_Aki == True:
        line_data.dropna(subset=['Aki(s^-1)'], inplace=True)
    return line_data


def calc_boltzmann(E: Quantity, T: Quantity):
    if not isinstance(E, Quantity):
        print("Please provide energies with appropriate units (eV or 1/cm)")
    E = E.to('eV', equivalencies=u.spectral()).value
    kT = (cst.k_B*T).to("eV").value
    return np.exp(-E/kT)


# TODO: I had defined a method in atomic_utils.py that was similar but used pd.DataFrame; I should remove redundancy
def get_LTE_pops(states: States, levels: pd.DataFrame, electron_temperature: float) -> np.array:
    if not isinstance(electron_temperature, Quantity):
        electron_temperature *= u.K
    beta = 1/(cst.k_B * electron_temperature)
    Z = partition_func(levels, electron_temperature)
    return (states.multiplicities * np.exp(-beta*states.energies) / Z).value


# TODO: move to atomic_utils.py
def compute_LTE_ionizations(n_e: Quantity, T: Quantity, ionization_energies: np.array, species: list,
                            partition_funcs: list) -> np.array:
    if not isinstance(T, Quantity):
        T *= u.K
    if not isinstance(n_e, Quantity):
        n_e /= u.cm**3
    
    saha_factors = np.ones_like(partition_funcs)
    alpha = (1/cst.h**3)*(2*np.pi*cst.m_e*cst.k_B * T)**(3/2)
    for i in range(len(species)-1):
        saha_factors[i+1] = 2*(partition_funcs[i+1]/partition_funcs[i])*(alpha/n_e) \
                                *np.exp(-ionization_energies[i]/(cst.k_B*T))
    # the ionization fractions are dependent on successively lower species
    saha_factors = np.cumprod(saha_factors)
    # normalize
    saha_factors /= saha_factors.sum()
    return saha_factors


def loadHTMLTable(html_path):
    """
    Mulholland+24 paper had HTML tables that I got from the MNRAS article
    """
    # for some reason it returns a list with the exact same contents twice
    print("Reading:", html_path)
    return pd.read_html(html_path)[0]

def loadSafronovaLines(file_path):
    """
        fd
    """
    data = pd.read_csv(file_path, sep=',')
    # convert config into something consistent with NIST energy level conventions
 
    '''n_i, J_i_str = re.split('[a-z]',data['Initial'])
    orbital_i = re.match(['a-z'], data['Initial'])
    # the above 2 lines will take '6s1/2' and assign n_i = '6', orbital_i = 's'
    # and J_i_str = '1/2'

    n_k, J_k_str = re.split('[a-z]', data['Final'])
    orbital_k = re.match('[a-z]', data['Final'])'''
    return data
    

def partition_func(levels: pd.DataFrame, T: float):
    if not isinstance(T, Quantity):
        T = T * u.K
    boltzmann = calc_boltzmann(levels['Level (cm-1)'].to_numpy() / u.cm, T)
    return np.sum(levels['g'].to_numpy() * boltzmann)


def drawGrotrian(levels: pd.DataFrame, lines: pd.DataFrame, line_label: str,
                  MAX_ENERGY_LEVEL=90_000,
                     draw_levels=True, line_color='blue'):
    # levels
    bound_states = levels[levels['Term'] != 'Limit']
    ionization_limit = levels[levels['Term'] == 'Limit']['Level (cm-1)'] # energy is 5th column
    bound_states = bound_states[bound_states['Level (cm-1)'].to_numpy(dtype=float) < MAX_ENERGY_LEVEL]
    
    J_vals = np.array([float(Fraction(x)) for x in bound_states['J']])
    #if lines[lines['Ek(cm-1)']].
    # lines
    #photoion_lines = lines[lines['Ek(cm-1)'].str.startswith('[')]
    # remove the [ ] to make them
    #photoion_lines['Ek(cm-1)'] = photoion_lines['Ek(cm-1)'].str.replace('[', '').str.replace(']', '')
    #print("These lines are photoionizing: ", photoion_lines)
    # get rid of them from the first list.
    #lines.drop(photoion_lines.index, inplace=True)
    lines = lines[lines['Ek(cm-1)'].to_numpy(dtype=float) < MAX_ENERGY_LEVEL]
    J_i = np.array([float(Fraction(x)) for x in lines['J_i']])
    J_k = np.array([float(Fraction(x)) for x in lines['J_k']])
    fig, ax = plt.subplots(figsize=(6,6))
 
    if draw_levels == True:
        # draw the levels
        ax.hlines(y=bound_states['Level (cm-1)'], xmin=J_vals - 0.25, xmax= 0.25 + J_vals,
                        color='dimgray', lw=.75)
        if MAX_ENERGY_LEVEL is None or MAX_ENERGY_LEVEL > ionization_limit.iloc[0]:
            ax.axhline(y=ionization_limit.iloc[0], xmin=0, xmax=1, ls='-', c='red', lw=0.5, label='Ionization limit')
        # for displaying J quantum number as x-axis
        J_min = np.min(J_vals)
        J_max = np.max(J_vals)
        J_grid = np.linspace(J_min, J_max, int(J_max - J_min + 1))
        ticks = [str(Fraction.from_float(j)) for j in J_grid]
        ax.set_xticks(J_grid, ticks)
    
    Ei = lines['Ei(cm-1)'].to_numpy(dtype=float)
    Ek = lines['Ek(cm-1)'].to_numpy(dtype=float)

    deltaE = np.abs(Ek-Ei)

    spectral_cmap = mpl.colormaps.get_cmap("jet_r")

    from matplotlib.colors import Normalize
    norm = Normalize(vmin=deltaE.min(), vmax=deltaE.max())
    color = lambda E_u, E_l: spectral_cmap(norm(E_u-E_l))

    for j_l, energy_l, j_u, energy_u in zip(J_i, Ei, J_k, Ek):
        arrow = FancyArrowPatch((j_l, energy_l), (j_u, energy_u),
                                    connectionstyle='arc3,rad=-0.3',
                                    arrowstyle='->',
                                    color=line_color,#color(energy_u, energy_l),
                                    mutation_scale=6,
                                    lw=0.5,
                                    linestyle='-',
                                    alpha=1)
        ax.add_patch(arrow)
        x_mid = (j_l + j_u)/2 - 1/2
        y_mid = (energy_u + energy_l)/2
        wavelength_nm = 1e7/np.abs(energy_u - energy_l)
        
        #ax.text(x_mid, y_mid, s=f"{wavelength_nm:.0f} nm", c=line_color,
        #        rotation=10, rotation_mode='anchor', ha='left', va='top')

    # draw the lines
    #ax.plot([J_i, J_k], [lines['Ei(cm-1)'], lines['Ek(cm-1)']], ls='-', c=line_color, lw=0.5)
    # draw maybe photoionizing lines too
    #Ji_ion = np.array([float(Fraction(x)) for x in photoion_lines['J_i']])
    #Jk_ion = np.array([float(Fraction(x)) for x in photoion_lines['J_k']])
    #ax.plot([Ji_ion, Jk_ion], [photoion_lines['Ei(cm-1)'], photoion_lines['Ek(cm-1)']])
    # manually create a handle to represent the different NIST lines it draws
    nist_line_handle = Line2D([0], [0], color=line_color) 
    ax.set_xlabel("J")
    ax.set_ylabel("Energy [cm$^{-1}$]")

    handles, labels= ax.get_legend_handles_labels()
    handles.extend([nist_line_handle])
    labels.extend([line_label])
    ax.legend(handles, labels, loc='lower right')
    #plt.xlim(left=-1/2, right=1/2 + np.max(np.concatenate([J_i, J_k])))
    plt.tight_layout()
    #plt.savefig("Grotrian_diagram_SrII_.png", dpi=300)
    plt.show()
    

if __name__ == '__main__':
    SrII_levels = loadEnergyLevelsNIST('../atomic_data/SrII_levels_NIST.csv')
    SrII_levels_newformat = loadEnergyLevelsNIST('../atomic_data/SrII_levels_NIST.csv', new_format=True)
    # NIST lines with experimental A_ki
    #SrII_lines_NIST = loadRadiativeTransitionsNIST('../atomic_data/SrII_lines_NIST.txt')
    # lines that also don't have measured A_ki
    SrII_lines_NIST_all = loadRadiativeTransitionsNIST('../atomic_data/SrII_lines_NIST_all.txt')
    SrII_lines_NIST = SrII_lines_NIST_all.dropna(subset=['Aki(s^-1)'])
    print("All enumerated lines in NIST", len(SrII_lines_NIST_all))
    # for display: Just the lines that are lacking A_ki
    SrII_lines_lacking = SrII_lines_NIST_all.drop(SrII_lines_NIST.index)
    for j in SrII_lines_NIST['J_i']:
        print(j)
    print('Number of lines lacking data:', len(SrII_lines_lacking))
    M24_tables = {'SrII_A': 'SrII_A_values',
                  'YII_A': 'YII_A_values',
                  'SrII_e': 'SrII_e_collisions',
                  'YII_e': 'YII_e_collisions'}
    
    Sr_lines_Safronova = loadSafronovaLines('../atomic_data/SrIITransitionRates_Safronova.csv')
    Sr_lines_M24 = loadHTMLTable('../atomic_data/Mulholland+24/' + M24_tables['SrII_A'] + '.html')
    #print(Sr_lines_M24)
    print("****")
    print(Sr_lines_Safronova)
    print("*****")
    drawGrotrian(SrII_levels, SrII_lines_NIST, 'NIST Experimental')
    #drawGrotrian(SrII_levels, SrII_lines_lacking, 'Unknown', line_color='gray', draw_levels=False)
    #print(computeLTEpop(SrII_levels, T=4_000*u.K))

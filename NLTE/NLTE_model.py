"""

Authors: Rasmus Damgaard, Aayush Arya
(mistakes are from Aayush)

"""

import io
import re
import time
import warnings
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Sequence

import astropy.constants as consts
import astropy.units as u
import matplotlib.pyplot as plt
import NLTE.collision_rates
import NLTE.atomic_data_loader

import numpy as np
import pandas
from astropy.modeling.physical_models import BlackBody
from astropy.modeling.powerlaws import SmoothlyBrokenPowerLaw1D
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import interp1d
from collections import namedtuple

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in divide",
    category=RuntimeWarning,
)
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in multiply",
    category=RuntimeWarning,
)

_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7}
Stage = namedtuple("Stage", "name indices resolved")   # indices: np.ndarray of matrix rows/cols


#################### Hyperparameters: Included atomic levels and physical parameters ####################

# TODO: handle fine structure level splitting properly. For now, we just assume equal splitting
# This is valid in the case of much higher transition rates between the ortho levels, than from either of them to the para levels
@dataclass 
class States:
    names : np.array = field(default_factory=lambda: ["11S", "23S", "21S", "23P", "21P", "33S", "31S", "33P", "33D", "31D", "31P"])#, "41S", "41P", "41D", "41F", "43s", "43P", "43D", "43F"])
    multiplicities : np.array = field(default_factory=lambda: np.array([1, 3, 1, 9, 3, 3, 1, 9, 15, 5, 3]))
    energies : np.array = np.array([0.00, 19.819614525, 20.615774823, 20.96408688908, 21.2180227112, 22.718466419, 22.920317359, 23.00707314571, 23.07365070854, 23.07407479777, 23.08701852960]) * u.eV
    ionization_species : np.array = field(default_factory=lambda: ["He II", "He III"])
    primary_species: str = field(default_factory=lambda: "He I")

    def __post_init__(self):
        self.all_names = self.names + self.ionization_species
    
    def __hash__(self):
        return hash(tuple(self.names))
    
    def __eq__(self, __value: object) -> bool:
        return self.names == __value.names and \
        (self.multiplicities == __value.multiplicities).all() and \
        (self.energies == __value.energies).all()

    def filter(self, names):
        mask = np.isin(self.names, names)
        return States(list(np.array(self.names)[mask]), self.multiplicities[mask], self.energies[mask])
    
    def add_state(self, name, multiplicity, energy):
        self.names = np.append(self.names, name)
        self.multiplicities = np.append(self.multiplicities, multiplicity)
        self.energies = np.append(self.energies, energy)
    
    def get_fancy_names(self):
        return {name: f"$1s{name[0:-2]}{name[-1].lower()}^{name[-2]}{name[-1]}$" for name in self.names} | {"He II": "$He^{+}$", "He III": "$He^{2+}$"}
    
    def texify_names(self):
        # for the bound states
        names_data = pandas.Series(self.names).apply(lambda x: x.split(" "))
        names_tex = []
        for i in range(len(names_data)):
            config, term, J = names_data[i]
            spin_mul, L, parity = [re.match('(\d+)(\w+)(\*?)', term)
                                        .group(i) for i in range(1, 4)]
            parity = parity.replace('*', '^{\circ}')
            names_tex.append('$' + config + '\ ' + f'^{spin_mul}${L}${parity}_{{{J}}}' + '$')
        # TODO: also handle ionization species properly
        if 'Sr II' in self.ionization_species:
            names_tex.append(self.ionization_species)
        self.tex_names = names_tex

    @staticmethod
    def read_states(filter = lambda table: table["n"] <= 4):
        nist_table = pandas.read_csv("atomic data/levels_nist.csv", delimiter=r",", usecols=lambda x: x not in ["Prefix", "Suffix"], dtype=str)
        nist_table = nist_table.apply(lambda x: x.str.removeprefix("=\"").str.removesuffix("\""), axis=1)
        nist_table = nist_table.dropna(subset=['g']) # drop the 
        for col in nist_table.columns:
            nist_table[col] = nist_table[col].str.removeprefix("=\"").str.removesuffix("\"")
            if col in ["Level (eV)", "Uncertainty (eV)"]:
                nist_table[col] = pandas.to_numeric(nist_table[col])
            if col in ["j", "g"]:
                nist_table[col] = pandas.to_numeric(nist_table[col])
        nist_table = nist_table[nist_table["Level (eV)"] < 30]
        nist_table["n"] = nist_table["Configuration"].str.split(".").apply(lambda x: sum(int(re.match("(\d+)(\w)(2?)", y).group(1))-1 for y in x)+1)

        nist_table["name"] = nist_table["n"].astype(str) + nist_table["Term"].str.replace("*", "")
        #for i, row in nist_table[nist_table["n"] <= 4].iterrows():
            #print(row)
        states = nist_table.groupby("name").agg({"Level (eV)": "min", "n": "min", "g" : "sum"}).sort_values("Level (eV)")
        selected_states = states[filter(states)]
        return States(list(selected_states.index.values), selected_states["g"].values, selected_states["Level (eV)"].values * u.eV)

def ion_ladder(states):
    """
    Ordered ion stages of this model atom (by ionization degree), from the States layout
    (all_names = resolved bound levels [0:n] then lumped ionization_species [n:]).  The resolved
    (primary) stage occupies indices 0..n-1; each lumped ion occupies a single index.
    """
    n = len(states.names)
    stages = [Stage(states.primary_species, np.arange(n), True)]
    stages += [Stage(name, np.array([n + k]), False)
               for k, name in enumerate(states.ionization_species)]
    return sorted(stages, key=lambda s: _ROMAN[s.name.split()[1]])


@dataclass
class MultiBrokenPowerLawProfile:
    exponents: Sequence[float] # magnitudes of the power law slopes; length N
    v_breaks: Sequence[float] # positions of the break(s); length N-1
    deltas: Sequence[float] # softness(es) of the break(s); length N-1
    amplitude: float = 1e7  # for normalization to a specific ejecta mass
    def __post_init__(self):
        self.exponents = np.asarray(self.exponents, dtype=float)
        self.v_breaks = np.asarray(self.v_breaks, dtype=float)
        self.deltas = np.asarray(self.deltas, dtype=float)
        self.v_ref = float(self.v_breaks[0])

        N = len(self.exponents)
        if len(self.v_breaks) != N - 1:
            raise ValueError("Need N-1 v_breaks for N alphas")
        if len(self.deltas) != N - 1:
            raise ValueError("Need N-1 deltas for N alphas")
        if np.any(self.v_breaks <= 0):
            raise ValueError("v_breaks must be positive")
        if np.any(self.deltas <= 0):
            raise ValueError("deltas must be positive")
        if not np.all(np.diff(self.v_breaks) > 0):
            raise ValueError("v_breaks must be strictly increasing")

    def __call__(self, v):
        """
        Evaluate rho(v). Accepts scalar or array-like v (must be positive).
        """
        v_arr = np.asarray(v, dtype=float)
        if np.any(v_arr <= 0):
            raise ValueError("v must be positive")

        value = self.amplitude * (v_arr / self.v_ref) ** (-self.exponents[0])
        for i in range(len(self.v_breaks)):
            vb = self.v_breaks[i]
            Delta = self.deltas[i]
            dalpha = self.exponents[i+1] - self.exponents[i]
            value *= (1.0 + (v_arr / vb) ** (1.0 / Delta)) ** (-dalpha * Delta)
        return value

def W_rel(v, v_phot):
    """
    Geometric dilution while taking into account specific intensity Doppler transformation
     and relativistic angle aberrations. See Arya et al (2026) Appendix A for a derivation.
    """
    # Lorentzian difference of v_phot and v, in units of c
    beta = (v_phot - v)/(1 - v_phot*v)
    # Lorentz factor
    gamma = 1/np.sqrt(1 - beta**2)
    # cutoff angle cosine up to which rays will be seen
    mu_c = np.sqrt(1 - (v_phot/v)**2)
    # corrected for angle aberrations
    mu_c_prime = (mu_c - beta)/(1 - mu_c*beta)
    return 0.5*gamma*(1 - mu_c_prime)*(1 + (beta/2)*(1 + mu_c_prime))

'''@lru_cache
def get_density_profile(M_ej, atomic_mass, mass_fraction):
    M_ej = M_ej * u.M_sun
    atomic_mass = atomic_mass * u.u
    # we calculate the density profile at t=1 day, and normalize it to 0.04 solar mass
    rho_0 =  M_ej / (quad(dMdv, 0.1, 0.5, args=1)[0] * u.g/u.cm**3)
    number_density_0 = (rho_0 * mass_fraction / atomic_mass).cgs.value
    return lambda v, t: rho(v, t, number_density_0)
'''
#rho = lambda v,t, rho0, p=5, v_0=0.2, t_0=1 : rho0 * (v/v_0)**-p * (t/t_0)**-3
# M = int dM/dV*dV/dr*dr/dv wrt dv
# r = 1 day * v
# M = int rho(v)*dV/dr*dr/dv wrt dv
# output in g/c
def dMdv(v, t):
    v = v*consts.c
    t = t*u.day
    dr_dv = 1*u.day
    r = 1*u.day * v
    dV_dr = 4*np.pi*r**2
    dM_dV = rho(v, t, 1*u.g/u.cm**3, v_0=0.2*consts.c, t_0=1*u.day)
    return (dM_dV.cgs * dV_dr.cgs * dr_dv.cgs * consts.c).cgs.value

# Environment class, contains all the parameters of the environment at a given time and radius, the inputs to the NLTE calculation
# The following parameters are calculated from the input parameters:
#   - Doppler shifted temperature
#   - Electron density
#   - Helium density
#   - Radiative power of non-thermal electrons
@dataclass
class Environment:
    # input values (can be set as named parameters to the constructor)
    t_d: float = 1.43 # days. Yes Days. The second cgs unit of time, apparently.
    T_phot: float = 4400  # K
    M_ejecta: float = 0.04 # solar masses ejected
    mass_fraction: float = 0.04 # mass fraction of strontium/helium
    atomic_mass: float = 88 # atomic mass of strontium/helium [u]
    mean_mass_rprocess: float = 140
    photosphere_velocity: float = 0.245 # photosheric velocity as a fraction of c
    line_velocity: float = 0.245 # velocity of the region to calculate at as a fraction of c
    maximum_velocity: float = 0.50 # of the ejecta, in fraction of 'c'
    density_profile: MultiBrokenPowerLawProfile = field(default_factory=lambda: MultiBrokenPowerLawProfile(exponents=[2,5,15], v_breaks=[0.25,0.38], deltas=[0.01,0.01]))
    # calculated values (Will be calculated from the input values)
    spectrum : BlackBody = None # Experienced spectrum at the ROI. Contains the doppler shifted temperature
    T_electrons: float = None # K temperature of the electrons (doppler shifted photosphere temperature)
    n_e: float = None # count/cm^3	
    n_He: float = None # count/cm^3
    eps_10: float = 1 # times 10^10 erg/s/g; controls the specific heating rate
    f_e: float = 2 # number of free electrons per atom
    # Calculate derived values based on the input values
    def __post_init__(self):
        # the line velocity can never be lower than the photosphere velocity because of occultation
        #self.line_velocity = np.maximum(self.line_velocity, self.photosphere_velocity)
        # Doppler shifted temperature according to the paper. Note that Tarumi+23 did not do this
        delta_v = np.maximum(self.line_velocity - self.photosphere_velocity, 0.) # safety in case v < v_phot
        if self.T_electrons is None: # if not set as anything, let radiation temperature = electron tempearture
            self.T_electrons = self.T_phot
        # commenting out the dopler shift reproduce Tarumi's results
        #self.T_phot = self.T_phot#/((1 + delta_v)/np.sqrt(1 - delta_v**2))
        self.T_electrons = self.T_electrons/((1+delta_v)/np.sqrt(1 - delta_v**2)) # Doppler shifted temperature
        # calculate W: geometric dilution factor
        if np.isclose(self.line_velocity, self.photosphere_velocity):
            W = 0.5 # at the photosphere: half the sky is photosphere (W_rel -> 0.5 as v -> v_phot)
        elif self.line_velocity < self.photosphere_velocity: # a safety check
            W=1 # NOTE: W is not defined behind the photosphere. 
            # Therefore, any calculation of the radiation field or level populations behind the photosphere should be ignored 
            # in practice, this doesn't affect any spectrum calculations as long as v_phot is appropriately defined.
        else:
            W = W_rel(self.line_velocity, self.photosphere_velocity)#0.5*(1-np.sqrt(1-(self.photosphere_velocity/self.line_velocity)**2)) # geometric dilution factor
        self.spectrum = BlackBody(self.T_phot * u.K, scale=W*u.Unit("erg/(s Hz sr cm2)")) 

        # the mean mass number, including helium AND r-process nuclei
        self.mean_mass_number = 1 / ((self.mass_fraction/self.atomic_mass) + (1 - self.mass_fraction)/self.mean_mass_rprocess)
        # if there's 75% helium, and 25% r-process ejecta, that is going to lower the "mean mass number"
        # of a particle chosen at random. It will be closer to helium mass than r-process mass
        # It is important to take this into account because the per particle heating rate would decrease
        base_profile = self.density_profile
        self.r_process_density = self.normalize_density(base_profile, self.mean_mass_rprocess)
        self.density_profile = self.normalize_density(base_profile,  self.mean_mass_number)
        self.species_density_profile = self.normalize_density(base_profile, self.atomic_mass)
        # normalize the electron density profile
        # adjust the radial structure of number of free electrons per atom; such that it starts at 2, and increases to 3.
        self.f_e *= (1 + 0.5*(self.line_velocity - self.photosphere_velocity)/(self.maximum_velocity - self.photosphere_velocity))
        # electron density
        self.n_e = self.f_e * self.r_process_density(self.line_velocity) * self.t_d**-3
        # number density of strontium or helium atoms.
        self.n_He = self.mass_fraction * self.species_density_profile(self.line_velocity) * self.t_d**-3
        #if self.atomic_mass == 4:
        #    self.n_e = 0.2 * self.n_He+ (1-self.mass_fraction)*self.f_e*self.r_process_density(self.line_velocity) * self.t_d**-3#self.f_e * self.density_profile(self.line_velocity) * self.t_d**-3 #1.5e8 * (self.line_velocity/0.2)**-5 * self.t_d**-3 # Extracted from the paper, see electron_model_reconstruction.ipynb
        self.rho = (self.density_profile(self.line_velocity) / u.cm**3)*(consts.m_p * self.mean_mass_number) * self.t_d**-3
        # Kasen & Barnes (2019) derived analytic expressions for thermalization efficiency and timescales
        # they depended on a factor 'eta' which is exactly 1 for constant density sphere, but varies when you have a
        # density profile. I'm going to calculate this eta.
        rho_constant_density = (self.M_ejecta * u.Msun) / ((4/3) * np.pi * (self.maximum_velocity * consts.c * self.t_d * u.day)**3)
        eta = (self.rho/rho_constant_density).cgs
        #print("rho:", self.rho.cgs)
        #print("Constant density sphere", rho_constant_density.cgs)
        #print("For v=", self.line_velocity, "eta: ", eta)
        #exit()
        # the electron thermalization timescale, in days
        self.t_e = 15 * eta**(2/3) * (self.M_ejecta/0.01)**(2/3) * (self.maximum_velocity/0.2)**-2
        #print("v=", self.line_velocity, " t_e: ", t_e, "days")
        # gamma ray thermalization timescale
        # NOTE: once again this was derived by them for a uniform density sphere and needs corrections
        #t_gamma = 1.3*(self.M_ejecta/0.05)**(1/2) * (self.maximum_velocity/0.1)**-1
        # the total thermalization efficiency = electrons + gamma rays
        f_therm = lambda t: 0.2 * (1 + t/self.t_e)**-1.5 #+ 0.5 * (1 - np.exp(-t_gamma**2/t**2))
        # Compute the radioactive per particle heating rate using <A> = 140 (r-process mean mass number)
        self.q_dot = ((self.eps_10 * 10**10 * u.erg/u.s/u.g)
                         * self.mean_mass_rprocess * u.u).to("eV/s").value \
                        * f_therm(self.t_d) # Thermalization efficiency of the particles
        # (q_dot = 1 eV/s per ion, as in Tarumi+23 / Sneppen+24c, was a test; see NLTE-Helium/ for that version)
        #print("Value of q_dot at 1 day:", self.q_dot)
        #self.q_dot = 1
        self.q_dot *= self.t_d**-1.3

    def normalize_density(self, profile, mass_number):
        def dM__dv(v):
            r = (v * consts.c * 1 * u.day).to("cm")#.value
            dMdV = profile(v) * u.g / u.cm**3
            dVdr = 4 * np.pi * r**2
            drdv = (1 * u.day)
            dMdv = ((dMdV) * (dVdr) * (drdv))
            return (consts.c * dMdv).cgs.value
        N_atoms = (self.M_ejecta * u.M_sun / (mass_number * u.u)).cgs.value
        norm_constant = N_atoms / quad(dM__dv, 0.1, 0.5)[0]
        #print("Normalization constant", norm_constant)
        #print(profile(0.2), "after normalization", norm_constant *profile(0.2)/1e8)
        # adjust the profile's amplitude
        profile.amplitude *= norm_constant
        return MultiBrokenPowerLawProfile(exponents=profile.exponents,
                                          v_breaks=profile.v_breaks,
                                          deltas=profile.deltas,
                                          amplitude=profile.amplitude)
        #return lambda v: norm_constant * profile(v)


def estimate_tau(env, states, y, A, mode='non-LTE', srII_fraction=None):
    if mode == 'non-LTE':
        assert y.T.shape[0] == len(states.all_names)
        n = y.T[:len(states.names)] * env.n_He / u.cm**3 
                                       # / u.cm**3
    else:
        # if LTE, then provide a SrII fraction from LTE ionization calc.
        n = y.T * srII_fraction * env.n_He / u.cm**3
                                    
    eps0 = 1/(4 * np.pi) # i dont like gauss units
    tau = np.zeros((len(n), len(n)))
    # The sobolev depth is calculated individually for each transition
    # Yes i know, loop, very inefficient, but this is a small matrix
    for i in range(len(n)): 
        for j in range(len(n)):
            dE = (states.energies[j] - states.energies[i])
            if dE <= 0:
                continue
            lam = dE.to("cm", equivalencies=u.spectral())
            tau[i,j] = lam**3*eps0 * A[i,j]* u.s**-1 * n[i]/2 * (states.multiplicities[j]/ states.multiplicities[i] - n[j]/n[i]) * (env.t_d * u.day)
            if np.isnan(tau[i,j]):
                tau[i,j] = 0.
    tau = np.maximum(tau,tau.T)+1e-8
    return tau


def estimate_LTE_tau(environment, states, level_pops, srII_fraction, radiative_process):
    """
    Sobolev optical depths and escape probabilities for fixed (LTE) level populations.

    The populations do not depend on the escape probability here, so no iteration is
    needed. The Sobolev optical depth always uses the bare Einstein A-values: the escape
    probability reduces the effective radiative *rates* in the rate equations, never tau.
    """
    tau = estimate_tau(environment, states, level_pops, radiative_process.A,
                       mode='LTE', srII_fraction=srII_fraction)
    beta = (1 - np.exp(-tau)) / tau
    return tau, beta


# Solves the NLTE equations for the given environment and states
# The solver uses the sobolev depth method to solve the NLTE equations
# Iteration works follows:
# First the NLTE equations are solved assuming optically thin conditions, 
# then the sobolev depth is calculated, the transition rates are adjusted, and the NLTE equations are solved again
# These are 
def solve_NLTE_sob(environment, states, nlte_solver, relaxation_steps = 10): 
    get_process = lambda solver, process: [p for p in solver.processes if isinstance(p, process)][0]
    radiative_process = get_process(nlte_solver, RadiativeProcess)
    n_bound = len(states.names) # number of bound states of primary ion included
    tau_prev = None
    beta = np.ones((n_bound, n_bound)) # beta is always <= 1
    # perform a few relaxation steps to get the correct sobolev depth

    for _ in range(relaxation_steps):
        y = nlte_solver.solve_steady_state()
        tau = estimate_tau(environment, states, y, radiative_process.A)
        if tau_prev is None:
            tau_prev = tau
        tau = (tau + tau_prev)/2
        tau_prev = tau
        beta = np.array((1-np.exp(-tau)) / tau)
        radiative_process.beta = beta
    # final occupancy of all levels and ionization stages
    occupancy_all = nlte_solver.solve_steady_state() #solve(1e6)            
    return occupancy_all, tau, beta



def steady_state_lin(rate_matrix):
    """
    Solve the steady-state balance M n = 0 subject to sum(n) = 1 by replacing
    the last equation with the normalization constraint. Avoids the precision
    loss of eigendecomposition when rates span >15 orders of magnitude.
    """
    A = np.array(rate_matrix, dtype=float, copy=True)
    A[-1, :] = 1.0
    b = np.zeros(len(A))
    b[-1] = 1.0
    steady_state = np.maximum(np.linalg.solve(A, b), 0.0)
    return steady_state / steady_state.sum()


def steady_state_eig(rate_matrix):
    #if np.any(np.isnan(rate_matrix)):
    #    print("NaN values found in", rate_matrix)
    #    exit()
    eigenvalues, eigenvectors = np.linalg.eig(rate_matrix)
    index = np.argmin(np.abs(eigenvalues))
    steady_state = eigenvectors[:, index].real
    # Adjust sign so that most entries are positive.
    if np.sum(steady_state < 0) > np.sum(steady_state >= 0):
        steady_state = -steady_state
    # Force nonnegative (this should not be necessary if the math is perfect)
    steady_state = np.maximum(steady_state, 0)
    steady_state = steady_state / steady_state.sum()
    return steady_state
    

# primary class, contains all the states and processes, and solves the system of differential equations
class NLTESolver:
    def __init__(self, environment, states = States(), processes = None):
        self.states = states
        self.environment = environment
        if processes is None:
            self.processes = [CollisionProcess(states, environment), 
                              RadiativeProcess(states, environment), 
                              PhotoionizationProcess(states, environment),
                              RecombinationProcess(states, environment), 
                              HotElectronIonizationProcess(states, environment)]
        else:
            self.processes = processes

    def get_transition_rate_matrix(self):
        return sum([process.get_transition_rate_matrix() for process in self.processes])

    def solve_steady_state(self):        
        rate_matrix = self.get_transition_rate_matrix()

        np.fill_diagonal(rate_matrix, -np.sum(rate_matrix, axis=0) + np.diag(rate_matrix))
        return steady_state_lin(rate_matrix)
    
        #print("Does this matrix contain NaNs initially?")
        #print(rate_matrix)
        '''if np.any(np.isnan(rate_matrix)):
            print("Yes there are NaN values here")
            print(self.environment)
            for process in self.processes:
                process_matrix = process.get_transition_rate_matrix()
                if np.any(np.isnan(process_matrix)):
                    print("NaNs are in", process.name, "matrix")
                    print(process_matrix)'''
    def solve(self, times):        
        rate_matrix = self.get_transition_rate_matrix()
        np.fill_diagonal(rate_matrix, -np.sum(rate_matrix, axis=0) + np.diag(rate_matrix))
        initial = np.ones(len(self.states.all_names)) / len(self.states.all_names)
        diff_eq = lambda t, n: rate_matrix@n
        if isinstance(times, np.ndarray):
            solution = solve_ivp(diff_eq, (0, max(times)), 
                             initial, t_eval=times, method="LSODA",  rtol=1e-8, atol=1e-40)
        else:   
            solution = solve_ivp(diff_eq, (0, times), 
                                 initial, method="LSODA",  rtol=1e-8, atol=1e-40)
        return solution.t, solution.y #* self.environment.n_He only return occupancy, not number density
        

# Handles state -> state transitions due to electron collisions
class CollisionProcess:
    def __init__(self, states, environment, C_matrix=None):
        self.states = states
        self.environment = environment
        #self.collision_rates = self.get_collision_rates() # NOTE: deprecated
        self.name = "Collision"
        self.C_matrix = C_matrix
        
    # NOTE: deprecated
    '''def get_collision_rates(self):
        gamma_table, temperatures = NLTE.collision_rates.get_effective_collision_strengths_table_Kington(tuple(self.states.names))
        gamma = interp1d(temperatures, gamma_table, bounds_error=True)(self.environment.T_electrons) 
        E_diff = self.states.energies[:,np.newaxis] - self.states.energies[None,:]
        exponential = np.exp(-np.maximum(E_diff, 0*u.eV) / (consts.k_B * self.environment.T_electrons * u.K))
        return 8.63*10**-6/(np.sqrt(self.environment.T_electrons) * self.states.multiplicities[None,:]) * gamma * exponential
    
    #NOTE: deprecated
    def get_transition_rate_matrix_Kingston(self):
        coeff_mat = np.zeros((len(self.states.all_names),len(self.states.all_names)))
        coeff_mat[:len(self.states.names), :len(self.states.names)] = self.collision_rates
        return coeff_mat*self.environment.n_e '''
    
    def get_transition_rate_matrix(self):
        if self.C_matrix is not None:
            M = np.zeros((len(self.states.all_names), len(self.states.all_names)))
            M[:len(self.states.names), :len(self.states.names)] = self.C_matrix
            return self.environment.n_e * M
        elif sum('He' in s for s in self.states.ionization_species) > 0:
            return NLTE.collision_rates.get_collision_rates_Ralchenko(self.states, self.environment.T_electrons)*self.environment.n_e
        elif 'Sr' in self.states.primary_species.split(" ")[0]: # for strontium
            return NLTE.collision_rates.get_collision_rates_mulholland(self.states, self.environment.T_electrons)*self.environment.n_e \
                    + NLTE.collision_rates.get_collisional_ionization_rates_strontium(self.states, self.environment.T_electrons)*self.environment.n_e
        else:
            raise Exception(f"AAYUSH DOESN'T KNOW HOW TO HANDLE {self.states.primary_species} collision rates")
# Handles state -> state transitions due to radiative processes (spontaneous emission, stimulated emission and absorption)
class RadiativeProcess:
    def __init__(self, states, environment):
        self.states = states
        self.environment = environment
        self.A, self.arbsorbtion_rate, self.stimulated_emission_rate = self.get_einstein_rates()
        self.beta = np.ones_like(self.A) # Sobolev escape probability of each line transition
        self.name = "Radiative"

    # calculates the naural decay, arbsorbtion rate and stimulated emission rate
    def get_einstein_rates(self):
        if 'He II' in self.states.all_names:
            A = get_A_rates_He(tuple(self.states.names)) * u.s**-1
        else:
            A = NLTE.atomic_data_loader.get_A_rates(
                                self.states.primary_species,
                                self.states.names) \
                                    * u.s**-1
            #A = get_A_rates(tuple(self.states.names)) * u.s**-1
        E_diff = self.states.energies - self.states.energies[:,np.newaxis]
        nu = np.maximum(np.abs(E_diff.to(u.Hz, equivalencies=u.spectral())), 1 * u.Hz)
        F_nu = (2 * consts.h * nu**3) / consts.c**2
        B_stimulation = A / F_nu
        B_absorbtion = B_stimulation.T * self.states.multiplicities[:,np.newaxis] / self.states.multiplicities
        rho_nu = u.sr * self.environment.spectrum(nu)
        stimulation_rate = rho_nu * B_stimulation
        absorbtion_rate = rho_nu * B_absorbtion
        return A.to("1/s").value, stimulation_rate.to("1/s").value, absorbtion_rate.to("1/s").value
        

    def get_transition_rate_matrix(self):
        coeff_mat = np.zeros((len(self.states.all_names),len(self.states.all_names)))
        coeff_mat[:len(self.states.names), :len(self.states.names)] = self.beta * (self.A + self.arbsorbtion_rate + self.stimulated_emission_rate)
        return coeff_mat
    
def _place_ionization(M, lo, up, rate):
    """Ionization lo->up, M[to,from].  Resolved SOURCE (X II->X III): `rate` is per bound level and
    each ionizes at it (total = rate . n(X II), no overcount).  Resolved TARGET (X I->X II): scalar
    `rate` is the total, deposited in the ground level (no n_levels overcount); pass an array to
    distribute."""
    if lo.resolved:
        M[up.indices[0], lo.indices] += rate
    elif up.resolved:
        M[up.indices[0], lo.indices[0]] += rate if np.ndim(rate) == 0 else 0
        if np.ndim(rate) != 0:
            M[up.indices, lo.indices[0]] += rate
    else:
        M[up.indices[0], lo.indices[0]] += rate

def _place_recombination(M, up, lo, coeff):
    """Recombination up->lo, M[to,from].  Resolved TARGET (X III->X II) takes a per-level array;
    lumped target takes a scalar."""
    if lo.resolved:
        M[lo.indices, up.indices[0]] += coeff
    elif up.resolved:
        M[lo.indices[0], up.indices] += coeff
    else:
        M[lo.indices[0], up.indices[0]] += coeff


# Handles state -> state transitions due to photoionization
class PhotoionizationProcess:
    def __init__(self, states, environment, ionization_rates=None):
        self.states = states
        self.environment = environment
        self.ionization_rates = ionization_rates
        if 'He II' in self.states.ionization_species:
            self.ionization_rates = get_ionization_rates(states, environment.spectrum)
        elif "Sr III" in self.states.ionization_species:
            self.ionization_rates = get_ionization_rates_strontium(states, environment.spectrum)
        self.name = "Photoionization"
        
    def get_transition_rate_matrix(self):
        coeff_mat = np.zeros((len(self.states.all_names),len(self.states.all_names)))
        #if 'He II' in self.states.ionization_species:
        #    coeff_mat[self.states.all_names.index("He II"), :len(self.states.names)] = self.ionization_rates
        #else:
        ladder = ion_ladder(self.states)
        k = next(i for i, s in enumerate(ladder) if s.resolved)
        if k + 1 < len(ladder):
            _place_ionization(coeff_mat, ladder[k], ladder[k+1], self.ionization_rates)
        else:
            raise Exception(f"Cannot assign photoionization rates for {ladder[k]}."
                            + "There's no higher ionization above it included")
        # test artificial Sr I -> II photoionization
        #coeff_mat[:len(self.states.names), self.states.all_names.index("Sr I")] = 1e6
        return coeff_mat
        
class RecombinationProcess:
    def __init__(self, states, environment, coeffs:dict = None):
        self.states = states
        self.environment = environment
        self.coeffs = coeffs
        self.alphaHeII = get_HeII_recombination_funcs(tuple(states.names))
        self.alphaHeIII = get_HeIII_recombination_func()
        self.alphaHeII_tot = get_total_HeII_recombination_coeff()
        self.alphaSrII = load_SrII_recombination_rates()
        self.alphaSrIII = load_SrIII_recombination_rates()
        self.alphaSrIV = load_SrIV_recombination_rates()
        self.alphaSrV = load_SrV_recombination_rates()
        self.name = "Recombination"

    def get_rate_matrix_Sr(self):
        """
        This is a terribly ugly way of doing this, but it was faster to write this
        """
        T = self.environment.T_electrons
        all_names  = self.states.all_names
        coeff_mat = np.zeros((len(all_names), len(all_names)))
        coeff_mat[all_names.index('Sr I'), :len(self.states.names)] \
                        = self.alphaSrII(np.log10(T)) * self.environment.n_e #self.alphaHeI_tot(np.log10(T))
        # NOTE: for strontium we are not using level-resolved recombination rates because the number of bound states included is limited
        # instead the total recombination rate is split into different energy levels by their multiplicities.
        # this choice doesn't seem to have negligible impact for the case of strontium.
        coeff_mat[ :len(self.states.names), all_names.index('Sr III')] = \
              self.alphaSrIII(np.log10(T)) * self.environment.n_e * (self.states.multiplicities / sum(self.states.multiplicities))
        coeff_mat[all_names.index('Sr III'), all_names.index('Sr IV')] = self.alphaSrIV(np.log10(T)) * self.environment.n_e
        if 'Sr V' in self.states.ionization_species:
            coeff_mat[all_names.index('Sr IV'), all_names.index('Sr V')] = self.alphaSrV(np.log10(T)) * self.environment.n_e
        return coeff_mat

    def get_transition_rate_matrix(self):
        coeff_mat = np.zeros((len(self.states.all_names),len(self.states.all_names)))
        if 'Sr I' in self.states.ionization_species:
            return self.get_rate_matrix_Sr()
        if self.states.primary_species == 'He I':
            T = self.environment.T_electrons
            for name, func in self.alphaHeII.items():
                coeff_mat[self.states.all_names.index(name), self.states.all_names.index("He II")] = func(np.log10(T)) * self.environment.n_e
            coeff_mat[self.states.all_names.index("He II"), self.states.all_names.index("He III")] = self.alphaHeIII(np.log10(T)) * self.environment.n_e
            return coeff_mat
        else:
            n_e, logT = self.environment.n_e, np.log10(self.environment.T_electrons)
            ladder = ion_ladder(self.states)
            for up, lo in zip(ladder[1:], ladder[:-1]):
                alpha_i = self.coeffs.get((up.name, lo.name))
                if alpha_i is None:
                    raise Exception(f"Error: no suitable recombination coeff for {up.name} -> {lo.name}")
                else:
                    alpha = alpha_i(logT)
                    _place_recombination(coeff_mat, up, lo, n_e * alpha)
            return coeff_mat

class HotElectronIonizationProcess:
    def __init__(self, states, environment, work_per_ion:dict = None):
        self.states = states
        self.environment = environment
        self.name = "Non-thermal electrons"
        # if user hasn't passed anything, use config defaults
        if work_per_ion is None: 
            element_name = states.primary_species.split(" ")[0]
            self.work_per_ion = NLTE.atomic_data_loader.ATOMIC_DATA_CONFIG[element_name]['work_per_ion']
        else:
            self.work_per_ion = work_per_ion

        
    def get_transition_rate_matrix(self):
        coeff_mat = np.zeros((len(self.states.all_names),len(self.states.all_names)))
        #all_names = self.states.all_names
        ladder = ion_ladder(self.states)
        for lo, up in zip(ladder[:-1], ladder[1:]):
            # get the work function of the parent ion (e.g. Sr I)
            w_i = self.work_per_ion.get(lo.name)
            if w_i is not None:
                _place_ionization(coeff_mat, lo, up, self.environment.q_dot / w_i)
            else:
                raise Exception(f"Couldn't find a work per ion for {lo.name} -> {up.name}")
        return coeff_mat
        '''if self.w is None:
            if 'He II' in self.states.ionization_species:
                coeff_mat[all_names.index("He II"), :len(self.states.names)] = self.environment.q_dot / self.w[0] 
                # coeff_mat[names.index("HeII"), names.index("11S")] = self.environment.q_dot / self.w[0]
                coeff_mat[all_names.index("He III"), all_names.index("He II")] = self.environment.q_dot / self.w[1]
        '''
        '''else:
            # from Sr I to all bound states of Sr II
            coeff_mat[ :len(self.states.names), all_names.index('Sr I')] = self.environment.q_dot / self.w[0] 
            coeff_mat[all_names.index("Sr III"), :len(self.states.names)] = self.environment.q_dot / self.w[1]
            coeff_mat[all_names.index("Sr IV"), all_names.index("Sr III")] = self.environment.q_dot / self.w[2]
            coeff_mat[all_names.index("Sr V"), all_names.index("Sr IV")] = self.environment.q_dot / self.w[3]
        return np.array(coeff_mat)'''

    
@lru_cache
def get_ionization_dict():
    with open("atomic data/he1.txt") as f:
        text = f.read()
    sections = re.split(r"^((?:\s+\d+){4,6}(?:\s+[\d.E+-]+){0,2})$", text, flags=re.MULTILINE)
    species = dict()

    for state, content in zip(sections[1::2], sections[2::2]):
        if content == "\n":
            continue
        spin_multiplicity, orbital_l, parity, n_symetry = map(int, state.split()[:4])
        n = n_symetry + orbital_l
        if orbital_l == 0 and spin_multiplicity == 3:
            n = n + 1 # because the 13s state does not exist, the 23s is first in the symmetry
        l = "SPDFGHIK"[orbital_l]
        state = str(n) + str(spin_multiplicity) + l
        (energies, cross) = np.loadtxt(io.StringIO(content), unpack=True)
        if len(energies) > 0:
            species[state] = (energies, cross)
    return species

def get_ionization_rates(states, spectrum):
    ionization_rates = []
    ionization_dict = get_ionization_dict()
    for state in states.names:
        energies, crossection = ionization_dict[state]
        E = (energies * u.Ry).cgs
        nu = E.to(u.Hz, equivalencies=u.spectral()) 
        sigma = (crossection * u.Mbarn).cgs
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            ionization_flux_article = u.sr * sigma * (spectrum(nu)/E)
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        ionization_rates.append(_trapz(ionization_flux_article, x=nu).to(1/u.s).value)
    return np.array(ionization_rates) * 4 * np.pi # TODO find out why the 16*pi is needed

@lru_cache
def _load_dougan_photoionization_blocks(data_path="./atomic_data/photoionization/x3837.op_8Lvs"):
    """
    Parse Dougan et al. Sr II photoionization cross-section blocks once and cache them.
    Each block has header: i NZ NE iSLP 2J E_IP[Ry] N_points, followed by N_points rows of (E_photon[Ry], sigma[Mb]).
    """
    blocks = []
    with open(data_path) as f:
        while True:
            header = f.readline().split()
            if len(header) < 7:
                break
            n_points = int(header[6])
            dat = np.loadtxt(f, max_rows=n_points)
            if len(dat) < 1:
                break
            slp = header[3]
            blocks.append({
                "index": int(header[0]),
                "L": int(slp[1]),
                "J": int(header[4]) / 2.0,
                "threshold_ry": -float(header[5]),
                "energy_ry": dat[:, 0],
                "sigma_mb": dat[:, 1],
            })
    return blocks


def _kramers_cross_section_srII(binding_ev, residual_charge=2.0, n_points=400, max_ratio=30.0):
    """Kramers (hydrogenic, Gaunt=1) photoionization cross-section for high-lying Sr II levels (> ~7 eV)."""
    rydberg_ev = 13.605693122994
    hz_per_ev = 2.417989242e14
    n_eff = residual_charge * np.sqrt(rydberg_ev / binding_ev)
    energy_ev = binding_ev * np.geomspace(1.0, max_ratio, n_points)
    sigma_cm2 = 7.906e-18 * n_eff / residual_charge**2 * (binding_ev / energy_ev) ** 3
    return energy_ev * hz_per_ev, sigma_cm2


@lru_cache
def get_ionization_rates_strontium(states, spectrum):
    """
    Photoionization rates for Sr II -> Sr III:
      * Dougan et al. (x3837.op_8Lvs) for the lowest 8 levels (< ~7 eV), with each block shifted
        so its threshold aligns with that level's exact NIST ionization energy.
      * Hydrogenic (Kramers) cross-sections for higher-lying levels (> ~7 eV).
    """
    from fractions import Fraction

    rydberg_cm = 109737.31568160
    rydberg_ev = 13.605693122994
    hz_per_ev = 2.417989242e14
    srII_ip_cm = 88965.18  # NIST Sr II -> Sr III ionization limit [cm^-1]
    srII_ip_ev = (srII_ip_cm / u.cm).to(u.eV, equivalencies=u.spectral()).value
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    blocks = _load_dougan_photoionization_blocks()

    # Parse (L, J) and NIST threshold [Ry] for each bound level in states
    level_L, level_J, level_th_ry, level_th_ev = [], [], [], []
    for name, E_ev in zip(states.names, states.energies.to(u.eV).value):
        parts = name.split()
        term = parts[1].replace("*", "")
        level_L.append("SPDFGHIK".index(term[-1]))
        level_J.append(float(Fraction(parts[2])))
        bind_ev = srII_ip_ev - E_ev
        level_th_ev.append(bind_ev)
        level_th_ry.append(bind_ev / rydberg_ev)

    # Match each Dougan block to its bound level by (L, J) and closest threshold energy
    dougan_by_level = {}
    for block in blocks:
        candidates = [
            idx for idx in range(len(states.names))
            if level_L[idx] == block["L"] and np.isclose(level_J[idx], block["J"])
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda idx: abs(level_th_ry[idx] - block["threshold_ry"]))
        if abs(level_th_ry[best] - block["threshold_ry"]) > 2e-3:
            continue
        # Shift block energy grid so its first point sits at this level's exact NIST threshold
        energy_ry = block["energy_ry"] - (block["energy_ry"][0] - level_th_ry[best])
        nu_hz = energy_ry * rydberg_ev * hz_per_ev
        sigma_cm2 = block["sigma_mb"] * 1e-18
        dougan_by_level[best] = (nu_hz, sigma_cm2)

    ionization_rates = []
    h_erg_s = consts.h.cgs.value
    for idx in range(len(states.names)):
        if idx in dougan_by_level:
            nu_hz, sigma_cm2 = dougan_by_level[idx]
        else:
            nu_hz, sigma_cm2 = _kramers_cross_section_srII(level_th_ev[idx])
        J_nu = spectrum(nu_hz * u.Hz).to("erg / (s Hz cm2 sr)").value
        integrand = 4.0 * np.pi * (J_nu / (h_erg_s * nu_hz)) * sigma_cm2
        rate = float(trapz_fn(integrand, nu_hz))
        ionization_rates.append(rate)
    return np.array(ionization_rates)

@lru_cache
def get_A_table_helium():
    get_n = lambda n, l, count: (int(n)-1)*2 if count else (int(n)-1)
    nist_table = pandas.read_csv("atomic data/A_rates_NIST.csv", dtype=str)
    nist_table = nist_table.apply(lambda x: x.str.removeprefix("=\"").str.removesuffix("\"") if x.dtype == object else x, axis=1)
    nist_table = nist_table[(nist_table['Aki(s^-1)'] != "")] # drop lines of no interest

    def get_state_name(config_series, term_series):
        n = config_series.str.findall(r"(\d+)(\w)(2?)").apply(lambda x: str(1+sum([get_n(*nlm) for nlm in x])))
        return n+term_series.str.replace("*", "")

    nist_table["lower_name"] = get_state_name(nist_table["conf_i"], nist_table["term_i"])
    nist_table["upper_name"] = get_state_name(nist_table["conf_k"], nist_table["term_k"])
    nist_table["A_rates"] = pandas.to_numeric(nist_table["Aki(s^-1)"])
    nist_table["g_k"] = pandas.to_numeric(nist_table["g_k"])
    nist_table["g_i"] = pandas.to_numeric(nist_table["g_i"])
    return nist_table

@lru_cache
def get_A_table():
    get_n = lambda n, l, count: (int(n)-1)*2 if count else (int(n)-1)
    nist_table = pandas.read_csv("atomic_data/SrII_lines_NIST_all.csv", dtype=str)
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
    nist_table["A_rates"] = pandas.to_numeric(nist_table["Aki(s^-1)"])
    nist_table["g_k"] = pandas.to_numeric(nist_table["g_k"])
    nist_table["g_i"] = pandas.to_numeric(nist_table["g_i"])
    return nist_table

@lru_cache
def get_A_rates_He(names):
    nist_table = NLTE.NLTE_model.get_A_table_helium()
    A_coefficients = np.zeros((len(names), len(names)))
    for (lower_name, upper_name, _), subtable in nist_table.groupby(["lower_name", "upper_name", "J_i"]):
        if not (lower_name in names and upper_name in names):
            continue

        weighted_A = np.average(subtable["A_rates"], weights = subtable["g_k"])
        A_coefficients[names.index(lower_name),names.index(upper_name)] += weighted_A
    return A_coefficients

@lru_cache
def get_A_rates(names):
    nist_table = NLTE.NLTE_model.get_A_table()
    #print("The NIST table read out is:", nist_table)
    A_coefficients = np.zeros((len(names), len(names)))
    for (lower_name, upper_name, _), subtable in nist_table.groupby(["lower_name", "upper_name", "J_i"]):
        if not (lower_name in names and upper_name in names):
            #print(f"No match for {lower_name} -> {upper_name}")
            continue
        
        weighted_A = np.average(subtable["A_rates"], weights = subtable["g_k"])
        #print("Found match for this one, setting A")
        A_coefficients[names.index(lower_name),names.index(upper_name)] += weighted_A
    return A_coefficients


@lru_cache
def load_SrII_recombination_rates():
    SrII_dat = np.loadtxt("./atomic_data/recombination/singh/singh_sr+_recombination.csv", skiprows=1, delimiter=',')
    return interp1d(np.log10(SrII_dat[:,0]), SrII_dat[:,1])

@lru_cache
def load_SrIII_recombination_rates():
    # columns = T, DR, RR, RR+DR
    SrIII_dat = np.loadtxt('./atomic_data/recombination/SrIII-SrII_DR_RR.dat', skiprows=1, delimiter=',')
    # take the log of the temperature column, because the cross-section (piecewise) scales linearly in log T, not T
    return interp1d(np.log10(SrIII_dat[:,0]), SrIII_dat[:,3])

@lru_cache
def load_SrIV_recombination_rates():
    SrIV_dat = np.loadtxt('./atomic_data/recombination/SrIV-SrIII_DR_RR.dat', skiprows=1, delimiter=',')
    return interp1d(np.log10(SrIV_dat[:,0]), SrIV_dat[:,3])

@lru_cache
def load_SrV_recombination_rates():
    SrIV_dat = np.loadtxt('./atomic_data/recombination/SrV-SrIV_DR_RR.dat', skiprows=1, delimiter=',')
    return interp1d(np.log10(SrIV_dat[:,0]), SrIV_dat[:,3])

@lru_cache()
def load_cross_sections():
    all_states = NLTE.NLTE_model.States.read_states(lambda table: (table["n"] <= 4))
    get_E = lambda name: all_states.energies[all_states.names.index(name)]
    get_g = lambda name: all_states.multiplicities[all_states.names.index(name)]

    def get_cross_sections(filename, fit_function):
        table = pandas.read_csv(filename, skiprows=6, skipfooter=5, engine="python", sep="\s+", index_col=[0,1], header=None, skip_blank_lines=True)
        clamped_fit_function = lambda E, A, i, f: np.where(E>get_E(f) - get_E(i), fit_function(E/(get_E(f) - get_E(i)), A), 0) * np.pi * consts.a0**2 * u.Ry / (get_g(i) * E)
        return {(i,f): partial(clamped_fit_function, A=A, i = i, f=f) for (i,f), A in table.T.to_dict("list").items()}

    sigmas = get_cross_sections("atomic data/dipole-allowed.csv",    lambda x, A: (A[0]*np.log(x) + A[1] + A[2]/x + A[3]/x**2 + A[4]/x**3)*(x+1)/(x+A[5]))\
        | get_cross_sections("atomic data/dipole-forbidden.csv", lambda x, A: (A[0] + A[1]/x + A[2]/x**2 + A[3]/x**3)*(x**2)/(x**2+A[4]))\
        | get_cross_sections("atomic data/spin-forbidden.csv",   lambda x, A: (A[0] + A[1]/x + A[2]/x**2 + A[3]/x**3)*(1)/(x**2+A[4]))
    return sigmas

# Returns the collision strenths, which should be mutliplied with the electron density to get the rates
@lru_cache()
def get_collision_strengths(select_state_names, T):
    all_states = NLTE.NLTE_model.States.read_states(lambda table: (table["n"] <= 4))
    get_E = lambda name: all_states.energies[all_states.names.index(name)]
    get_g = lambda name: all_states.multiplicities[all_states.names.index(name)]
    sigmas = load_cross_sections()
    electron_v_distibution = lambda v: (consts.m_e /(2*np.pi*consts.k_B * T))**(3/2) * 4* np.pi * v**2 * np.exp(-consts.m_e * v**2 /(2*consts.k_B * T))
    v_to_E = lambda v: 1/2 * consts.m_e * v**2
    integrand = lambda v, sigma: electron_v_distibution(v) * v * sigma(v_to_E(v))
    E_range = np.geomspace(1e-7, 1e5, 10000) * u.eV
    v_range = np.sqrt(2*E_range/consts.m_e)
    index = list(select_state_names)
    collision_strengths = np.zeros((len(index), len(index)))
    for (i,f), sigma in sigmas.items(): 
        if i not in index or f not in index:
            continue
        # these are excitations, so i is the lower state and f is the upper state
        # rate_matrix[i,f] on the other hand is the rate from f to i
        i_index = index.index(i)
        f_index = index.index(f)
        _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        rate = _trapz(integrand(v_range, sigma), v_range).to(u.cm**3/u.s).value
        collision_strengths[f_index, i_index] = rate
        # Calculate the deexcitation rate from f to i
        # Easier to come down if lower multiplicity is lower, and if the energy difference greater
        w_ratio =  get_g(i) / get_g(f)
        delta_E = get_E(f) - get_E(i)
        collision_strengths[i_index, f_index] = rate * w_ratio * np.exp(delta_E/(consts.k_B* T))
    return collision_strengths

# Get recombination coefficients for He III -> II
@lru_cache()
def get_HeIII_recombination_func():   
    return interp1d([3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0], 
                    [9.73e-12, 8.42e-12, 7.28e-12, 6.28e-12, 5.42e-12, 4.67e-12, 4.02e-12, 3.46e-12, 2.96e-12, 2.55e-12, 2.18e-12])

# Returns the recombination coefficient for He II-> He I, which should be mutliplied with the electron density to get the rates
@lru_cache() 
def get_HeII_recombination_funcs(select_state_names):
    T, recombination_dict, total_recomb_rate = read_recombination_data()
    subset_dict = {name: data for name, data in recombination_dict.items() if name in select_state_names and name != "11S"}
    subset_sum = sum(subset_dict.values(), T*0)
    ground_coeff = recombination_dict["11S"]
    normalization_coeff = (total_recomb_rate - ground_coeff) / subset_sum
    renormalized_dict = {name: interp1d(np.log10(T), data * normalization_coeff) for name, data in subset_dict.items() }
    renormalized_dict["11S"] = interp1d(np.log10(T), ground_coeff)
    return renormalized_dict

# This returns the total recombination coefficient (summing over all states)
# from He II -> He I. I was using this for testing purposes, actually in the Sr II model.
# in the helium model, it's actually the state specific He II -> I recombination rates that
# are used
@lru_cache()
def get_total_HeII_recombination_coeff():
    # instead of state-specific recombination rates, total-recombination rates are assumed
    # and we will test the sensitivity to whether entirety the ground or metastables are pop
    return interp1d(np.linspace(3., 4., 11, endpoint=True), # between 1,000 to 10,000 K
                        [1.99E-12, 1.71E-12, 1.47E-12, 1.27E-12, 1.09E-12, 9.32E-13,
                         7.98E-13, 6.84E-13, 5.85E-13, 5.00E-13, 4.28E-13]) # Rates taken from Table IV of Nahar (2010) 

def read_recombination_data():
    with open("atomic data/he1.rrc.ls.txt") as recomb_data:
        filecontent = recomb_data.readlines()
    
    T = np.array(list(map(float,"".join(filecontent[298:312]).strip().replace("(Ry)",  "").replace("(K)", "").replace("\n", "").split())))

    coeff_filecontent = "".join(filecontent[314:])
    exp_number_format = r"[-+]?\d\.\d+E[+-]\d{2}"
    recombination_dict = {}
    for statelabel, title, data in re.findall(f"(?:(\d{{8}}\.\d{{4}}) {exp_number_format}|(.*)=)\s+((?:{exp_number_format}\s+)+)", coeff_filecontent):
        recombination_rates = np.array(list(map(float, data.strip().split())))
        if statelabel:
            n = int(statelabel[-4:-2])
            n = max(1,n) # for some fucking reason the ground state is n=0, but the first exited is n=2
            l = int(statelabel[-2])
            label = f"{n}{statelabel[0]}{'SPDFGHIK'[l]}"
            recombination_dict[label] = recombination_rates
        else:
            if title == "with dr rc added, net total":
                total_recomb_rate = recombination_rates
    return T, recombination_dict, total_recomb_rate

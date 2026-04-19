
from collections.abc import Iterable
from functools import cache, partial
from astropy.modeling.physical_models import BlackBody
from astropy.units import Quantity
from line_formation import LineTransition, Photosphere
from NLTE.NLTE_model import (MultiBrokenPowerLawProfile, CollisionProcess,
                             Environment, HotElectronIonizationProcess,
                             NLTESolver, PhotoionizationProcess,
                             RadiativeProcess, RecombinationProcess, States)
from pathos.multiprocessing import ProcessingPool
from scipy.interpolate import interp1d

import multiprocessing as mp
import astropy.constants as cst
import astropy.units as u
import matplotlib as mpl
import matplotlib.pyplot as plt
import os
import time
import cProfile
import numpy as np
import pandas as pd

import misc
import NLTE.NLTE_model

import util.atomic_utils as atomic_utils
import util.utils as utils

# number of CPU cores; later used for parallelization of NLTE calculations
NUM_CORES = mp.cpu_count()

ATOMIC_MASS = 88 # of strontium
# truncate all data above this level (for now)
MAX_ENERGY_LEVEL = 25_000.0 # cm-1, corresponds to 400 nm from ground state.

# other than Sr II
ionization_stages_names = ['Sr I', 'Sr III', 'Sr IV', 'Sr V']

spectra_root= './Spectral Series of AT2017gfo/'
xshooter_dir = spectra_root + '1.43-9.4 - X-shooter/dereddened+deredshifted_spectra/'

file_idx = lambda day: [str(day) in name for name in os.listdir(xshooter_dir)].index(1)
file_names = os.listdir(xshooter_dir)
# call xshooter_data(1.43) or xshooter_data(1.4) to get the spectrum of t=1.43 days
xshooter_data = lambda day: np.loadtxt(xshooter_dir + file_names[file_idx(day)])
# NOTE: This assumes there's only one file with e.g. '+1.43d' in its filename in the dir

# and same shit with SOAR spectra
soar_dir = spectra_root + '1.47-10.5 days - Gemini + SOAR/'
get_soar_file = lambda day: [str(day) in name for name in os.listdir(soar_dir)].index(1)
#soar_spec = lambda day: np.loadtxt(soar_dir + get_soar_file(day), )

# and ANU spectrum of 0.92 days
anu_spec = np.loadtxt(spectra_root + "0.92 days - ANU/anufit_spectrum_dered.dat", skiprows=1)

# utility functions used later, to access properties of e.g. RadiativeProcess or RecombinationProcess
get_process = lambda solver, process: [p for p in solver.processes if isinstance(p, process)][0]
get_rate_matrix = lambda solver, process: get_process(solver, process).get_transition_rate_matrix()


sr_filepath_dict = {"Sr I": "./atomic_data/SrI_levels_NIST.txt",
     "Sr II": "./atomic_data/SrII_levels_NIST.csv",
     "Sr III": "./atomic_data/SrIII_levels_NIST.txt",
     "Sr IV": "./atomic_data/SrIV_levels_NIST.txt",
     "Sr V": "./atomic_data/SrV_levels_NIST.txt"}


telluric_cutouts = np.array([
    [6790, 6970], # NOTE: I chose this by visually looking at the spectra
    [7490, 7650], # also same; NOTE: remember that telluric subtraction can be wrong
    [9150, 9700],
    [10950, 11600],
# I have been a bit generous in the choice, although the subtraction distorts the continuum
# in a broader range than this
    [12400, 12700],
    [13100, 14950], 
    [17550, 20600]
])

# to mask out while fitting blackbody to the spectrum
absorption_region = (7000, 9700)

# in addition, mask out some of the absorption regions while fitting a blackbody.
all_masked_regions = np.append(telluric_cutouts,[
                            [3200, 4000],
                            (7000, 10500)
                        ], axis=0)


def get_names(levels_df: pd.DataFrame) -> list:
    """
    Extract level "names" from a NIST atomic energy levels .csv file
    """
    configs = levels_df['Configuration'].apply(lambda s: s.split('.')[1])
    return (configs + ' ' +  levels_df['Term'] + ' ' + levels_df['J']).tolist()


def get_line_transition_data(tau_matrix, beta_matrix, states, level_occupancy):
    """
    Takes the N x N tau matrix returned by the methods in NLTE_model.py, and gives a list of optical depths
        (and corresponding line wavelengths)
    This is later used in spectrum calculation.
    """
    optical_depths = []
    line_wavelengths = []
    g_upper = []
    g_lower = []
    n_upper = []
    n_lower = []
    escape_probs = []
    normalized_occupancy = np.array(level_occupancy[:len(states.names)])
    normalized_occupancy /= normalized_occupancy.sum()
    #print("SHAPE OF THE TAU MATRIX", tau_matrix.shape)
    for i in range(tau_matrix.shape[0]):
        for j in range(tau_matrix.shape[0]):
            if i <= j: continue
            optical_depths.append(tau_matrix[i,j])
            escape_probs.append(beta_matrix[i,j])
            line_wavelengths.append(np.abs(states.energies[i] - states.energies[j]) \
                                        .to('AA',equivalencies=u.spectral()))
            if states.energies[i] > states.energies[j]:
                g_upper.append(states.multiplicities[i])
                g_lower.append(states.multiplicities[j])
                n_upper.append(normalized_occupancy[i])
                n_lower.append(normalized_occupancy[j])
            else:
                g_upper.append(states.multiplicities[j])
                g_lower.append(states.multiplicities[i])
                n_upper.append(normalized_occupancy[j])
                n_lower.append(normalized_occupancy[i])
    return optical_depths, escape_probs, line_wavelengths, g_upper, g_lower, n_upper, n_lower


def load_strontium_levels(ion_stage='Sr II', MAX_ENERGY_LEVEL=None) -> pd.DataFrame:
    # Energy levels from NIST
    levels = atomic_utils.loadEnergyLevelsNIST(file_path=sr_filepath_dict[ion_stage])
    # there's an odd-parity state of the 4p6.8p J=1/2 whose energy is not listed in NIST. This has been discarded
    # it shouldn't matter as it's around ~75,000 cm-1 anyways

    # the ionization limit is included in this, so remove that and keep it separate	
    ionization_limit = levels[levels['Configuration'].str.contains('Sr')] # Sr III ionization limit
    levels.drop(ionization_limit.index, inplace=True)
    if MAX_ENERGY_LEVEL is not None:
        # drop all energy levels above a certain energy threshold for now
        return levels[levels['Level (cm-1)'] < MAX_ENERGY_LEVEL]
    else:
        return levels

# NOTE: Loading of the line data happens in NLTE.NLTE_model.py, this is just for states
def get_strontium_states(species):
    levels = load_strontium_levels(species, MAX_ENERGY_LEVEL)
    #state_names = SrII_levels['Configuration'] 
    level_energies = levels['Level (cm-1)'].to_numpy() / u.cm
    states_instance = States(names=get_names(levels),
                    multiplicities=levels['g'].to_numpy(),
                    energies=level_energies.to(u.eV, equivalencies=u.spectral()),
                    # for now, ...
                    ionization_species=ionization_stages_names,
                )
    return states_instance


def _compute_tau_shell_sr(v_line, epoch, v_phot, T_phot, T_electrons, mass_fraction, ne_profile):
    atomic_mass=88
    #print("epoch", epoch, "v_line", v_line, "n_e", n_e, "n_Sr", n_Sr)
    #print(f"Initializing t={epoch} for line_velocity", v_line, "T_phot", T_phot, "T_electrons", T_electrons,
    #      "mass fraction", mass_fraction, "v_phot", v_phot, 'n_e', n_e, 'n_Sr', n_Sr)
    env = Environment(t_d=epoch, T_phot=T_phot, mass_fraction=mass_fraction,
                    atomic_mass=atomic_mass, photosphere_velocity=v_phot,
                    line_velocity=v_line, T_electrons=T_electrons, density_profile=ne_profile)

    processes = [
                            RadiativeProcess(SrII_states, env),
                            CollisionProcess(SrII_states, env),
                            HotElectronIonizationProcess(SrII_states, env),
                            RecombinationProcess(SrII_states, env),
                            PhotoionizationProcess(SrII_states, env)
                        ]
    #print(SrII_states.tex_names)
    #print("Transition rate matrix for collision process:\n", processes[1].get_transition_rate_matrix())
    #utils.display_rate_timescale(processes[1].get_transition_rate_matrix(), SrII_states,
    #                             process_name = processes[1].name, environment=env)

    solver = NLTESolver(env, SrII_states, processes=processes)
    pops, tau_mat, beta_mat = NLTE.NLTE_model.solve_NLTE_sob(env, SrII_states, solver)

    depths, escape_probs, wavelengths, g_up, g_lo, n_up, n_lo = get_line_transition_data(
        tau_mat, beta_mat, SrII_states, pops
    )
    return depths, escape_probs, pops, g_up, g_lo, n_up, n_lo, wavelengths



def compute_tau_LTE(v_line, epoch, T_phot, mass_fraction, v_phot, ne_profile):
    atomic_mass = 88
    env = Environment(t_d=epoch, T_phot=T_phot, mass_fraction=mass_fraction,
                    atomic_mass=atomic_mass,
                        photosphere_velocity=v_phot,
                    line_velocity=v_line, T_electrons=T_phot, density_profile=ne_profile)
    rad_process = RadiativeProcess(SrII_states, env)
    
    lte_pops = atomic_utils.get_LTE_pops(SrII_states, load_strontium_levels(), electron_temperature=T_phot)
    #print(f"LTE populations for temperature {T_phot}:", lte_pops, f"at epoch {epoch}")

    ion_states = ['Sr I', 'Sr II', 'Sr III', 'Sr IV', 'Sr V']
    sr_ion_energies = np.array([5.70, 11.03, 42.88, 56.28]) * u.eV
    lte_ionizations = atomic_utils.compute_LTE_ionizations(env.n_e, env.T_phot, sr_ion_energies, ion_states, sr_partition_funcs(T_phot))
    # what fraction of it is Sr II?
    srII_frac = lte_ionizations[1]#/np.sum(lte_ionizations)
    #if np.isclose(v_line, v_phot):
    #print(f"LTE Sr II frac at v_line={v_line} (t={epoch} days: ", srII_frac)
    #print("SrII_frac", srII_frac, 'at v=',v_line,'n_e', env.n_e, 'T_phot', env.T_phot)
    tau_lte, beta_lte = NLTE.NLTE_model.estimate_LTE_tau(env, SrII_states, lte_pops, srII_frac, rad_process)
    depths, escape_probs, wavelengths, g_up, g_lo, n_up, n_lo = get_line_transition_data(
        tau_lte, beta_lte, SrII_states, lte_pops,
    )
    return depths, escape_probs, lte_pops, g_up, g_lo, n_up, n_lo, wavelengths


#tau_phots_epochs = []
if __name__ == "__main__":
    with cProfile.Profile() as pr:
        SrII_states = get_strontium_states('Sr II')
        SrII_states.texify_names() # TODO: make this get called automatically post-init in NLTE_model.py
        sr_partition_funcs = lambda T: [atomic_utils.partition_func(load_strontium_levels(ion_stage), T)
                                        for ion_stage in ['Sr I', 'Sr II', 'Sr III', 'Sr IV', 'Sr V']]
        
        
        fig, ax = plt.subplots(figsize=(8,6))
        # a dictionary of the epoch -> electron temperature (which sets collision and recombination rates)
        T_elec_epochs = {0.92: 5500,
                        1.17: 4900,
                        1.43: 4400,
                        2.42: 3200,
                        3.41: 2900,
                        4.40: 2800}
        
        model_line_colors = ['slategray']*2 + list(mpl.colormaps['Spectral'](np.linspace(0, 1., len(T_elec_epochs)-2)))
        
        # put the telluric masks
        flux_min_grid = -5.5E-16 * np.ones(100)
        flux_max_grid = 9E-16 * np.ones(100)
        for (left, right) in telluric_cutouts:
            horizontal_grid = np.linspace(left, right, 100)
            ax.fill_between(horizontal_grid, flux_max_grid, flux_min_grid, fc='silver', alpha=0.25)
        

        '''for (left, right) in [[6900, 11900]]:
            horizontal_grid = np.linspace(left, right, 100)
            f_max_grid = 4e-16*np.ones_like(horizontal_grid)
            f_min_grid = -2e-16*np.ones_like(horizontal_grid)
            ax.fill_between(horizontal_grid, f_max_grid, f_min_grid, fc='silver', alpha=0.25)
            ax.text(9_000, -1e-16,r"1$\mu$m feature", c='dimgray', ha='center', va='center')
            ax.vlines([left, right], ymin=-2e-16, ymax=4e-16, ec='silver', alpha=0.6)'''
        # now plot the spectra, blackbody + pcygni fits
        wavelength_grid = np.linspace(2350, 24000, 10_000) * u.AA

        T_phots = np.array([5200, 4900, 4400, 3200, 2900, 2800])

        offsets = np.array([+5., 
                            +2.8, -0.4, -2., -3.5, -5])*1E-16
        scale = np.array([0.8, 0.8, 1.5, 2.5, 3., 3.5])
        #v_outs = #[0.45, 0.425, 0.35, 0.286, 0.25] #[0.4, 0.4, 0.35, 0.3, 0.28]
        v_phots = np.array([0.38, 0.295, 0.29, 0.26, 0.225, 0.20])
        #v_outs = [0.50, 0.42, 0.4, 0.35, 0.28, 0.26]
        v_outs =  0.50*np.ones_like(v_phots)#[0.50, 0.5, 0.5, 0.38, 0.33, 0.3]#
        #v_phots = [0.26, 0.24, 0.22, 0.18, 0.16]#[0.236, 0.19, 0.18, 0.162]#[0.2, 0.13, 0.12, 0.11]
        mass_fractions = np.array([0.001, 0.001, 0.0005, 0.005, 0.015, 0.025])#
        lte_mass_fractions = [0.002, 0.002, 0.0001, 0.0005, 0.001, 0.0015]
        #misc.plot_ionization_temporal(np.array([4400, 3200, 2900, 2800]), np.array([1.43, 2.42, 3.41, 4.40]),
        #                       np.array(v_phots))
        #tau_wavelength = None

        #tau_v = lambda v, vphot, tauref, ve: tauref*np.exp((vphot-v)/ve)
        
        
        anu_spec[:,1] *= 1e-17
        salt_spec = np.loadtxt("./Spectral Series of AT2017gfo/1.17 days - SALT spectra/SALT_new_eg1_flux_calibrated_r+i.txt")
        #ax.plot(anu_spec[:,0], anu_spec[:,1], ls='-', alpha=0.4, label='$0.92$ days')
        #ax.plot(salt_spec[:,0], 0.7*salt_spec[:,1]+2e-16, alpha=0.8, lw=1, c='cornflowerblue', label='$t=1.17$ days')


        v_shells = np.linspace(0.1, 0.5, 20)
        #spectrum_residuals = np.zeros(len(ne_profiles))
        my_density_profile =  MultiBrokenPowerLawProfile(exponents=[2,5,15], v_breaks=[0.25,0.38], deltas=[0.01,0.01])
        #misc.plot_velocity_shells(T_elec_epochs.keys(), v_phots, v_outs, my_density_profile, mass_fractions)
        for k, density_profile in enumerate([my_density_profile]):
            for i, (epoch, T_e) in enumerate(T_elec_epochs.items()):
                tau_shells = []

                # I'll need this environment to display some timescales
                dummy_env = Environment(t_d=epoch, T_phot=T_phots[i], mass_fraction=mass_fractions[i],
                                atomic_mass=ATOMIC_MASS, photosphere_velocity=v_phots[i],
                                line_velocity=v_phots[i], T_electrons=T_e)
                print("Number density of Sr at v_phot=", v_phots[i], " is ", dummy_env.n_He)
                recomb = RecombinationProcess(SrII_states, dummy_env)
                processes = [
                            RadiativeProcess(SrII_states, dummy_env),
                            CollisionProcess(SrII_states, dummy_env),
                            HotElectronIonizationProcess(SrII_states, dummy_env),
                            RecombinationProcess(SrII_states, dummy_env),
                            PhotoionizationProcess(SrII_states, dummy_env)
                        ]
                solver = NLTESolver(dummy_env, SrII_states, processes=processes)
                #sr_coll_matr = get_rate_matrix(solver, CollisionProcess)
                sr_rad_matrix_init = get_rate_matrix(solver, RadiativeProcess)
                recombination_matrix = get_rate_matrix(solver, RecombinationProcess)
                non_thermal_matrix = get_rate_matrix(solver, HotElectronIonizationProcess)
                photoionization_matrix = get_rate_matrix(solver, PhotoionizationProcess)

                eta = (photoionization_matrix + non_thermal_matrix)/recombination_matrix.T
                #print("Ratio of photoionization to non-thermal", photoionization_matrix/non_thermal_matrix)
                #utils.display_rate_timescale(recombination_matrix, SrII_states, 'Recombination', dummy_env)
                #print("Ratio of ionization to recombination: ", eta)
                # the radiative rate matrix gets updated by the escape probability once you compute tau
                pops, tau_mat, beta_mat = NLTE.NLTE_model.solve_NLTE_sob(dummy_env, SrII_states, solver)
                
                print(f'Sr II frac at t={epoch}', sum(pops[:len(SrII_states.names)]))
                
                # now this should be the updated matrix.
                sr_rad_matrix_beta = get_rate_matrix(solver, RadiativeProcess)

                ion_states = ['Sr I', 'Sr II', 'Sr III', 'Sr IV', 'Sr V']
                sr_ion_energies = np.array([5.70, 11.03, 42.88, 56.28]) * u.eV

                lte_ionizations = atomic_utils.compute_LTE_ionizations(dummy_env.n_e,
                                                                        dummy_env.T_phot,
                                                                        sr_ion_energies,
                                                                        ion_states,
                                                                        sr_partition_funcs(dummy_env.T_phot))
                print(f"LTE Sr II frac at t={epoch}", lte_ionizations[1])
                #print("Ratio of rate matrix before/after", sr_rad_matrix_beta/sr_rad_matrix_init)

                sr_coll_matrix = get_rate_matrix(solver, CollisionProcess)
                #utils.display_rate_ratio(sr_coll_matrix/(sr_rad_matrix_beta), SrII_states, "Collisional-to-Radiative Ratio",
                #                         dummy_env, bound_states_only=False)
                #print("Ratio of photoionization to non-thermal ionization rate")
                #print((photoionization_matrix/non_thermal_matrix).tolist())
                #utils.display_rate_timescale(photoionization_matrix, SrII_states,
                #                                'Photoionization', dummy_env)
                #utils.display_rate_timescale(recombination_matrix, SrII_states,
                #                                'Recombination', dummy_env)
                #utils.display_rate_timescale(sr_coll_matr/sr_rad_matrix, SrII_states,
                #                            'Collisional-to-Radiative Rate Ratio', dummy_env)
                #utils.display_rate_timescale(sr_coll_matr, SrII_states,
                #                            'Radiative', dummy_env)

                mp.context._force_start_method('spawn')
                compute_tau_shell_worker = partial(_compute_tau_shell_sr,
                                                #epoch=epoch,
                                                #T_phot=T_phots[i],
                                                    #T_electrons=T_e,
                                                    #atomic_mass=88,
                                                    #mass_fraction=mass_fractions[i],
                                                    #v_phot=v_phots[i]
                                                    )
                _compute_LTE_tau_worker = partial(compute_tau_LTE
                                                #epoch=epoch, T_phot=T_phots[i],
                                                #mass_fraction=mass_fractions[i],
                                                #v_phot=v_phots[i]
                                                )
                #if epoch != 2.42: continue
                t_i = time.time()
                with ProcessingPool(NUM_CORES) as pool:
                    results = pool.map(lambda params: compute_tau_shell_worker(*params),
                                            [(v_shells[idx],
                                            epoch,
                                            v_phots[i],
                                            T_phots[i],
                                            T_e,
                                            mass_fractions[i],
                                            density_profile)
                                            for idx in range(len(v_shells))])
            
                    lte_results = pool.map(lambda params: _compute_LTE_tau_worker(*params),
                                        [(v_shells[v_i],
                                            epoch,
                                            T_phots[i],
                                            lte_mass_fractions[i],
                                            v_phots[i],
                                            density_profile
                                            ) for v_i in range(len(v_shells))])
                print("Time taken for nLTE calculation:", time.time() - t_i, "seconds")
                print("COUNTING!: ", i, epoch, T_e)
                # 'plum', 'orchid', 'mediumpurple', 'mediumslateblue',
                colors = ['mediumslateblue', 'mediumpurple'] + list(mpl.colormaps['coolwarm'](np.linspace(0, 1., len(T_elec_epochs)-2)))
                mark_offsets = [-0.5e-16, 
                                -0.9E-16, 0., -2.7E-17, -0.7E-16, -0.9E-16]
                # mark the Sr II triplets
                if True: 
                    # the wavelength at which the strontium triplet lines are located
                    # which I will later mark
                    triplets = np.array([10917.8, 10039.4, 10330.14])
                    ax.vlines(triplets * (1-v_phots[i]+0.05), 2e-16 + offsets[i] + mark_offsets[i],
                                        3e-16 + offsets[i] + mark_offsets[i],lw=1,
                                ls='--',ec=colors[i], alpha=0.6)
                    #a_left, a_right, a_ht, a_vertical = (triplets[0], (-v_phots[i])*triplets[0], offsets[i],0.)
                    #ax.arrow(a_left, a_right, a_ht, a_vertical)
                    #ax.annotate("", xytext=(0, 0), xy=(triplets[0], offsets[i]), arrowprops=dict(arrowstyle="<-"))
                
                # there's XShooter spectra for 1.4 day onwards
                if epoch >= 1.4:
                    spec_ep = xshooter_data(day=epoch)
                # the 1.17 day spectrum is from SALT
                elif epoch == 1.17:
                    spec_ep = salt_spec
                # and 0.92 day spectrum from ANU
                elif epoch == 0.92:
                    spec_ep = anu_spec
                # sets the amplitude, etc. of the fitted blackbody 
                #T_bb = [6368.6,
                #        5379.6, #- 150,
                #        3691.1,
                #        3151.0,
                #        2864.3]
                temp_constraint = None
                #if epoch == 0.92:
                #    temp_constraint = 7200 #K
                fitted_cont = utils.fit_blackbody(spec_ep[:,0], spec_ep[:,1], all_masked_regions,
                                                requested_T=temp_constraint)
                #continuum_model = utils.BlackBodyFlux()
                #fitter = fitting.LevMarLSQFitter()
                #best_fit_continuum = fitter(continuum_model, spec_ep[:,0], spec_ep[:,1])
                # only thing that needs to be tuned is then the mass_fraction
                #fitted_spectral_line = utils.fit_planck_with_pcygni(spec_ep[:,0], spec_ep[:,1], telluric_cutouts_albert)
                T = fitted_cont.params['T'].value
                T_sigma = fitted_cont.params['T'].stderr
                amplitude = fitted_cont.params['amplitude'].value
                print("Value of amplitude:", amplitude)
                print("Calculated luminosity distance:",
                    utils.calc_luminosity_distance(amplitude, v_phots[i] * cst.c, epoch * u.day))
                print(rf"Fitted blackbody temperature: {T:.1f} K")
                t_days = epoch * u.day
                # photospheric radius at which the line formation begins.
                R_ph = (v_phots[i]*cst.c * t_days).to("cm").value
                # the flux is diluted also due to the distance to the observer. This information was contained
                # in the fit. Now, I will later rescale the flux from the line formation code to 
                # match the observer
                flux_scale_amplitude = (1/(np.pi*R_ph**2)) * amplitude * 1e-20
                # this continuum object will be passed to the line formation code.
                continuum = BlackBody(temperature = T * u.K, scale=1*u.Unit("erg/(s cm2 Hz sr)"))
                
                '''sr_coll_matr = get_rate_matrix(solver, CollisionProcess)
                    recombination_matrix = get_rate_matrix(solver, RecombinationProcess)
                    nonthermal_matrix = get_rate_matrix(solver, HotElectronIonizationProcess)
                    
                    utils.display_rate_timescale(recombination_matrix, SrII_states.tex_names + ionization_stages_names,
                                            'Recombination', environment)
                    utils.display_rate_timescale(nonthermal_matrix, SrII_states.tex_names + ionization_stages_names,
                                            'Non-thermal Ionization', environment)
                '''
                
                # plot the spatial profile of tau
                if False:
                    misc.plot_tau_shells(tau_shells, tau_wavelength)
                    misc.plot_mean_ionization(v_shells, shell_occupancies, epoch)
                print("At t=",epoch, "T_phot", T_phots[i], "T_electrons", T_e, "mass_fraction", mass_fractions[i])
                #misc.print_luminosities(SrII_states, line_luminosities, tau_shells)
                #misc.print_line_things(SrII_states, v_shells, shell_occupancies, tau_shells)
                

                # convert these list objects to a numpy array
                tau_shells, escape_probs, shell_occ, g_upper, g_lower, n_up_grids, n_lower_grid, resonance_wavelengths = zip(*results)
                tau_shells   = np.array(tau_shells)
                shell_occ    = np.array(shell_occ)
                n_upper_grid   = np.array(n_up_grids)
                n_lower_grid   = np.array(n_lower_grid)
                escape_probs = np.array(escape_probs)

                #misc.compare_ionization_profile(v_shells, SrII_states, dummy_env, shell_occ, T_e, epoch, sr_partition_funcs(T_phots[i]))
                
                tau_lte, escape_prob_lte, shell_occ_lte, g_upper, g_lower, n_upper_lte, n_lower_lte, resonance_wavelengths_lte = zip(*lte_results)
                tau_lte = np.array(tau_lte)
                n_upper_lte = np.array(n_upper_lte)
                n_lower_lte = np.array(n_lower_lte)
                escape_prob_lte = np.array(escape_prob_lte)
                #print("Level populations", shell_occ.shape, shell_occ[0,:])
                #exit()
                normed_phot_pop = shell_occ[0,:len(SrII_states.names)]/np.sum(shell_occ[0,:len(SrII_states.names)])
                print("Ratio with LTE populations", normed_phot_pop/np.array(shell_occ_lte)[0,:])
                #print(f"Tau at photosphere at epoch {epoch}")
                #print(tau_shells[0,:])
                #tau_phots_epochs.append(tau_shells[0,:])
                #print("for lines", resonance_wavelengths[0])
                #exit()
                line_transition_objects = []

                for j, line_wavelength in enumerate(resonance_wavelengths[0]):
                    # ignore forbidden lines that are too weak and will not be visible
                    if line_wavelength.to("nm").value > 2_000: continue

                    def W(r, r_min):
                        """
                        The geometric dilution factor.
                        """
                        r = np.maximum(r, r_min)
                        return (1 - np.sqrt(1-(r_min/r)**2)) / 2

                    idx_phot = np.argmin(v_shells - v_phots[i])
                    #print(n_upper_lte)
                    
                    n_upper_dilute_lte = n_upper_lte[idx_phot,j] * W(v_shells, v_phots[i])#* np.ones_like(v_shells)#
                    # only the upper level needs to be diluted, for the excited state
                    # this in principle will dilute n_upper also for the forbidden line (where the upper level is the metastable state)
                    # in principle that is wrong and not needed, but I only care about 400nm and 1um for now.
                    n_lower_dilute_lte = n_lower_lte[idx_phot,j] * np.ones_like(v_shells)

                    #print("Escape probability for", line_wavelength.to("nm").value, "is", escape_probs[:,j])
                    triplet_lines = [10917.8, 10039.4, 10330.14]
                    for line in triplet_lines:
                        if np.isclose(line, line_wavelength.to("AA").value, rtol=1e-3) and epoch == 0.92:
                            print("Line Data for ", line_wavelength.to("nm"))
                            
                            '''
                            print("n_lower", n_lower_grid[:,j].tolist())
                            print("n_upper", n_upper_grid[:,j].tolist())
                            print("Tau:", tau_shells[:,j].tolist())
                            print("v_grid", list(v_shells))
                            
                            print("g_upper", g_upper[0][j])
                            print("g_lower", g_lower[0][j])
                            print("n_lower_LTE", n_lower_lte[:,j].tolist())
                            print("n_upper_LTE", n_upper_lte[:,j].tolist())
                            print("beta:", escape_probs[:,j].tolist())
                            print("v_grid", list(v_shells))
                            print("g_upper", g_upper[0][j])
                            print("g_lower", g_lower[0][j])
                            
                            '''
                        #print("n_lower", n_lower_dilute_lte[:].tolist())

                    #print("LTE populations", n_upper_dilute_lte.to_list())
                    #v_e = 0.32
                    #vel_exp = np.exp(-(v_shells)/v_e)#/np.exp(v_shells[0]/v_e)
                    #tau_exp = tau_shells[0,j]*vel_exp
                    line_transition = LineTransition(
                                            (line_wavelength).to("cm").value,
                                            tau_shells[:,j],#equatorial ejecta
                                            tau_shells[:,j],#, # polar ejecta
                                            escape_probs[:,j],
                                            escape_probs[:,j],
                                            v_shells, 
                                            g_upper[0][j], 
                                            g_lower[0][j], 
                                            n_upper_grid[:,j], 
                                            n_lower_grid[:,j]
                                    )
                    
                    line_transition_objects.append(line_transition)
                
                lte_transition_objects = [
                                LineTransition(
                                    (wavelength).to("cm").value,
                                    tau_lte[:,j], # equatorial ejecta np.zeros_like(tau_shells[:,j]),#
                                    tau_lte[:,j], # polar ejecta
                                    escape_prob_lte[:,j],
                                    escape_prob_lte[:,j],
                                    v_shells, 
                                    g_upper[0][j], 
                                    g_lower[0][j], 
                                    n_upper_lte[:,j], 
                                    n_lower_lte[:,j]
                                )
                        for j, wavelength in enumerate(resonance_wavelengths_lte[0])
                            if wavelength.to('nm').value < 2_000
                ]
                #print(resonance_wavelengths)
                #print(lte_transition_objects)
                #exit()
                if True:
                    # plot the observed spectrum
                    nan_mask = ~np.isnan(spec_ep[:, 1])
                    # plot the spectrum before telluric subtraction was done.
                    if epoch > 1.17:
                        pass
                        #ax.step(spec_ep[nan_mask,0], scale[i]*spec_ep[nan_mask,2]+ offsets[i], ls='-', color='darkgray', alpha=0.4, lw=0.75) #/fitted_cont.eval(wavelength_grid=spec_ep[:,0]) - i 
                    # plot the telluric subtracted spectrum
                    ax.step(spec_ep[nan_mask,0], scale[i]*spec_ep[nan_mask,1]+ offsets[i], ls='-', color=colors[i], lw=0.75,
                                    alpha=0.8, label=f'$t={epoch:.2f}$ days')
                    
                    observer_angle = -np.pi/8#
                    # and then compute and plot synthetic spectrum
                    photosphere = Photosphere(v_phot=(v_phots[i] * cst.c).cgs.value, 
                                            v_max=(v_outs[i] * cst.c).cgs.value,
                                            t_d=(epoch * u.day).cgs.value,
                                            continuum=continuum,
                                            line_list=line_transition_objects,
                                            polar_opening_angle=np.pi/3,
                                            observer_angle=observer_angle,
                                            T_phot_comoving=T_phots[i])
                    
                    lte_photosphere = Photosphere(v_phot=(v_phots[i] * cst.c).cgs.value, 
                                            v_max=(v_outs[i] * cst.c).cgs.value,
                                            t_d=(epoch * u.day).cgs.value,
                                            continuum=continuum,
                                            line_list=lte_transition_objects,
                                            polar_opening_angle=np.pi/3,
                                            observer_angle=observer_angle,
                                            T_phot_comoving=T_phots[i])
                    if epoch >= 0.92:
                        #photosphere.visualize_source_function()
                        #lte_photosphere.visualize_source_function()
                        pass
                    #exit()
                    full_wav_grid, spectrum_flux = photosphere.calc_spectrum()
                    #full_wav_grid_lte, lte_spectrum_flux = lte_photosphere.calc_spectrum()
                    #exit()
                    spectrum_flux *= flux_scale_amplitude
                    #lte_spectrum_flux *= flux_scale_amplitude
                    ax.plot(full_wav_grid, scale[i]*spectrum_flux + offsets[i],# marker='.',
                                        ls='-.', ms=1, c=model_line_colors[i], lw=1)

                    #ax.plot(full_wav_grid_lte, scale[i]*lte_spectrum_flux + offsets[i], marker='.',
                    #                    ls='-', ms=1, c=model_line_colors[i], lw=1.,)
                    ax.fill_between(full_wav_grid, scale[i]*spectrum_flux + offsets[i],
                            scale[i]*fitted_cont.eval(wavelength_grid=full_wav_grid) + offsets[i],# hatch='.', ec='w',
                                        fc="#ecd2dd", alpha=0.5)#'#ebc3d4'
                    
                    # place text stating X(Sr) at an appropriate height
                    desired_text_loc = 3_900 # i know, weird choice of number
                    if epoch == 1.17:
                        desired_text_loc = 6300
                    if epoch == 0.92:
                        desired_text_loc = 6300
                    valid_flux = ~np.isnan(spec_ep[:, 1])  # Mask for valid flux values
                    valid_indices = np.where(valid_flux)[0]  # Indices of valid flux
                    closest_index = valid_indices[np.argmin(np.abs(spec_ep[valid_indices, 0] - desired_text_loc))]
                    loc_flux = spec_ep[closest_index, 1]

                    ax.text(x=desired_text_loc, y=offsets[i] + loc_flux -0.1E-16, ha='left',
                                s=r'$X_{\rm{Sr}}=' + rf'{mass_fractions[i]*100:.2f} \%$', c=colors[i])#s=f"$t={epoch}$ days", c=colors[i])#
                    ax.plot(wavelength_grid, scale[i]*fitted_cont.eval(wavelength_grid=wavelength_grid) + offsets[i],
                                ls='-', color='dimgray', #label=f"{T:.2f} $\pm$ {T_sigma:.2f}",
                                lw=0.5,)
                    
                    # overplot Swift-UVOT photometry
                    if epoch == 0.92:
                        swift_uvot_phot = np.array([[3431.4303172067657, 3.7387663382677025e-16, 5.4229879381201765e-17, 388.6973735941286],
                        [2574.8106276298963, 2.5913688689382614e-16, 4.9462102531106275e-17, 343.14303172067656],
                        [2224.2402575602873, 5.425938405527584e-17, 2.5380952908126773e-17, 246.58763318455547]])
                        #wav = [2243.15, 2593.87, 3464.83]
                        #y_flux = np.array([5.3e-17, 2.67e-16, 3.51e-16])
                        #y_max = [7.64e-17, 3.18e-16, 4.03e-16]
                        #y_err = np.array(y_max) - np.array(y_flux) 
                        #x_range = abs(np.array([1977, 2223, 3041]) - np.array(wav)) 
                        ax.errorbar(swift_uvot_phot[:,0], scale[i]*swift_uvot_phot[:,1] + offsets[i], yerr=scale[i]*swift_uvot_phot[:,2], xerr=swift_uvot_phot[:,3], marker='o',
                                                c=colors[i], ls='', ms=3, capsize=2, alpha=0.7, label='$t=1.05$ days')
                    
                    #ax.set_ylim(top=3.8E-16, bottom=-3.9E-16)
                    #ax.set_xlim()
                    
                    #ax.set_xscale('log')
                    #from matplotlib.ticker import ScalarFormatter
                    #ax.set_xticks([4000, 6000, 10000, 14000, 20000])
                    #ax.set_yticks([])
                    #plt.gca().yaxis.set_major_formatter(ScalarFormatter()) 
                    #plt.gca().xaxis.set_major_formatter(ScalarFormatter()) 

                    #ax.ticklabel_format(axis='x', style='plain')
                    ax.set_ylabel(r'Flux [erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$]')
                    ax.set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
                    #plt.savefig(f'fitted_cpygni_{observer_angle:.1f}.png', dpi=300)
                    #if epoch >= 4.4:
                    #photosphere.visualize_polar_3D()
                    #photosphere.visualize_polar_region()
                    # TODO: 
                    #display_time_solution(t, level_occupancy, tau_all_timesteps, environment)
            if k == 0:
                pass
        ax.set_ylabel(r'Flux [Scaled and Offset]')
        ax.set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
        ax.set_yticks([]) # get rid of y-axis ticks; the axis is rescaled and offset anyways
        #ax.set_xscale('log')

        #ax.set_xlim(left=2400, right=24000)
        #ax.set_ylim(top=8.5E-16)
        
        #ax.set_xscale('log')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'fitted_pcygni.png', dpi=300)
        plt.show()

import multiprocessing as mp
import os
from functools import partial

from astropy.constants import c, h, k_B, m_e
from astropy.modeling.physical_models import BlackBody
from astropy.units import Quantity
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathos.helpers.mp_helper import starargs
#os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
#os.environ["OMP_NUM_THREADS"] = "1"
from pathos.multiprocessing import ProcessingPool

import NLTE.NLTE_model
from line_formation import LineTransition, Photosphere
from NLTE.NLTE_model import (CollisionProcess, Environment,
                             HotElectronIonizationProcess, NLTESolver,
                             PhotoionizationProcess, RadiativeProcess,
                             RecombinationProcess, States, MultiBrokenPowerLawProfile)
from misc import get_line_transition_data  # , display_time_solution

mp.set_start_method('spawn', force=True)

import time

import astropy.units as u
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import util.utils as utils

helium_states = States()

# will be used for multi-threading
#num_cores = mp.cpu_count()

spectra_root= './Spectral Series of AT2017gfo/'
xshooter_dir = spectra_root + '1.43-9.4 - X-shooter/dereddened+deredshifted_spectra/'

file_idx = lambda day: [str(day) in name for name in os.listdir(xshooter_dir)].index(1)
file_names = os.listdir(xshooter_dir)
# call xshooter_data(1.43) or xshooter_data(1.4) to get the spectrum of t=1.43 days
xshooter_data = lambda day: np.loadtxt(xshooter_dir + file_names[file_idx(day)])

salt_spec = np.loadtxt("./Spectral Series of AT2017gfo/1.17 days - SALT spectra/SALT_new_eg1_flux_calibrated_r+i.txt")


T_elec_epochs = {1.17: 4900,   
                1.43: 4400,
                2.42: 3200,
                3.41: 2900,
                4.40: 2800}

#v_outs_sr = [0.50,0.42, 0.42, 0.35, 0.28, 0.26]
#v_phots_sr = [0.30, 0.245, 0.24, 0.21, 0.17, 0.15]
v_outs = [0.5, 0.5, 0.5, 0.5, 0.5]#[0.45, 0.425, 0.38, 0.3, 0.3]
v_phots = np.array([0.245, 0.24, 0.21, 0.175, 0.15]) + 0.05


# mass fraction of helium in the polar ejecta (v2_A140 best-fit X_He)
mass_fractions_polar = np.array([0.47, 0.075, 0.0092, 0.0082, 0.014])
# this one is currently irrelevant
#mass_fractions_eq = [1.0 ,0.5, 0.0003, 0.30, 1.]

ne_profile = MultiBrokenPowerLawProfile(exponents=[2,5,15], v_breaks=[0.25,0.38], deltas=[0.01,0.01])


def _compute_tau_shell_helium(v_line, states, epoch, v_phot, T_phot, T_electrons, mass_fraction, ne_profile):
    atomic_mass = 4
    env = Environment(t_d=epoch, T_phot=T_phot, mass_fraction=mass_fraction,
                          atomic_mass=atomic_mass, photosphere_velocity=v_phot,
                          line_velocity=v_line, T_electrons=T_electrons, density_profile=ne_profile)
    
    processes = [
            RadiativeProcess(helium_states, env),
            CollisionProcess(helium_states, env),
            HotElectronIonizationProcess(helium_states, env),
            RecombinationProcess(helium_states, env),
            PhotoionizationProcess(helium_states, env)
        ]
    
    for process in processes:
        if np.any(np.isnan(process.get_transition_rate_matrix())):
            print("NaN values in the matrix for:", process.name)
            print("Rate matrix for: ", process.name, "\n", process.get_transition_rate_matrix())
            exit()
    #for process in processes:
    #    utils.display_rate_timescale(process.get_transition_rate_matrix(), all_state_names=helium_states.all_names,
    #                                 process_name = process.name, environment=env)
    
    solver = NLTESolver(env, states, processes=processes)
    pops, tau_mat, beta_mat = NLTE.NLTE_model.solve_NLTE_sob(env, states, solver)
    depths, escape_probs, wavelengths, g_up, g_lo, n_up, n_lo = get_line_transition_data(
        tau_mat, beta_mat, states, pops
    )
    return depths, escape_probs, pops, g_up, g_lo, n_up, n_lo, wavelengths


offsets = np.array([2.5, 0., -2.0, -3.5, -5])*1E-16
scale = np.array([0.8, 1.2, 2.5, 3., 3.5])



aayush_colors = ['mediumpurple'] + list(mpl.colormaps['coolwarm'](np.linspace(0, 1., len(T_elec_epochs) -1)))
colors = ['slategray'] + list(mpl.colormaps['Spectral'](np.linspace(0, 0.8, len(T_elec_epochs)-1)))


fig, ax = plt.subplots(figsize=(8,6))



# just used the same as albert; found elsewhere in the code
telluric_cutouts_albert = np.array([
    #[3000, 4500], # that's an absorption region
    #[5330, 5740], # I don't know why this is cut out from t=1.43d
    [6790, 6970], # NOTE: I chose this by visually looking at the spectra
    #[7070, 7300], # same as above
    [7490, 7650], # also same; NOTE: remember that telluric subtraction can be wrong
    [8850, 9700],
    [10950, 11600],
# I have been a bit generous in the choice, although the subtraction distorts the continuum
# in a broader range than this

    # [9940, 10300], # why was this masked?
    [12400, 12600],
    [13100, 14950], # was 14360
    [17550, 20050] # was 19000
])

all_masked_regions = np.append(telluric_cutouts_albert,[
                            [3200, 4000],
                            (7000, 10500)
                        ], axis=0)

wavelength_grid = np.linspace(3250, 23000, 10_000) * u.AA

mp.context._force_start_method('spawn')
if __name__ == "__main__":
    for i, (epoch, T_elec) in enumerate(T_elec_epochs.items()):
        #T_elec -= 200
        #if epoch != 2.42: continue
        if epoch == 1.17:
            spec_ep = salt_spec
        else:
            spec_ep = xshooter_data(day=epoch)

        # sets the amplitude, etc. of the fitted blackbody 
        fitted_cont = utils.fit_blackbody(spec_ep[:,0], spec_ep[:,1], all_masked_regions)
        # only thing that needs to be tuned is then the mass_fraction
        #fitted_spectral_line = utils.fit_planck_with_pcygni(spec_ep[:,0], spec_ep[:,1], telluric_cutouts_albert)
        T = fitted_cont.params['T'].value
        T_sigma = fitted_cont.params['T'].stderr
        amplitude = fitted_cont.params['amplitude'].value / np.pi
        
        # this continuum object will be passed to the line formation code.
        continuum = BlackBody(temperature = T * u.K, scale=1*u.Unit("erg/(s cm2 Hz sr)"))
        
        dummy_env = Environment(t_d=epoch, T_phot=T_elec, mass_fraction=mass_fractions_polar[i],
                                atomic_mass=4, photosphere_velocity=v_phots[i],
                                line_velocity=v_phots[i], T_electrons=T_elec)
        
        processes = [
                    RadiativeProcess(helium_states, dummy_env),
                    CollisionProcess(helium_states, dummy_env),
                    HotElectronIonizationProcess(helium_states, dummy_env),
                    RecombinationProcess(helium_states, dummy_env),
                    PhotoionizationProcess(helium_states, dummy_env)
                ]

        solver = NLTESolver(dummy_env, helium_states, processes=processes)
        pops, tau_mat, beta_mat = NLTE.NLTE_model.solve_NLTE_sob(dummy_env, helium_states, solver)

        print("Electron density at photosphere", dummy_env.n_e)
        ion_frac = pops[:len(helium_states.names)].sum()
        print("Ionization fraction of helium", ion_frac, pops[len(helium_states.names):])
        # utility functions used later, to access properties of e.g. RadiativeProcess or RecombinationProcess
        get_process = lambda solver, process: [p for p in solver.processes if isinstance(p, process)][0]
        get_rate_matrix = lambda solver, process: get_process(solver, process).get_transition_rate_matrix()

        he_coll_matrix = get_rate_matrix(solver, CollisionProcess)
        he_rad_matrix = get_rate_matrix(solver, RadiativeProcess)

        #utils.display_rate_ratio(he_coll_matrix/he_rad_matrix, helium_states, "Collision-to-Radiative ratio",
        #                         dummy_env, bound_states_only=True)

        v_shells = np.linspace(v_phots[i], 0.50, 20)
        # NOTE: This is where the multi-threading happens
        t_i = time.time()

        with ProcessingPool(14) as pool:
            compute_tau_shell_eq = partial(_compute_tau_shell_helium)
            compute_tau_shell_polar = partial(_compute_tau_shell_helium)
            results_equatorial = pool.map(starargs(compute_tau_shell_eq), 
                                          [(v_shells[idx],
                                            helium_states,
                                          epoch,
                                          v_phots[i],
                                          T_elec,##T_phots[i],
                                          T_elec,
                                          mass_fractions_polar[i],
                                          ne_profile)
                                    for idx in range(len(v_shells))])
            
            results_polar = pool.map(starargs(compute_tau_shell_polar),
                                      [(v_shells[idx],
                                        helium_states,
                                          epoch,
                                          v_phots[i],
                                          T_elec,##T_phots[i],
                                          T_elec,
                                          mass_fractions_polar[i],
                                          ne_profile)
                                    for idx in range(len(v_shells))])
            #pool.close()
            
        print("Time taken for nLTE calculations=", time.time() - t_i, "seconds")
        tau_shells_eq, escape_probs_eq, shell_occ_eq, g_upper, g_lower, n_up_grids_eq, n_lower_grid_eq, resonance_wavelengths = zip(*results_equatorial)
        tau_shells_eq   = np.array(tau_shells_eq)
        shell_occ_eq    = np.array(shell_occ_eq)
        n_upper_grid_eq   = np.array(n_up_grids_eq)
        n_lower_grid_eq   = np.array(n_lower_grid_eq)
        escape_probs_eq = np.array(escape_probs_eq)


        tau_shells_polar, escape_probs_polar, shell_occ_polar, g_upper, g_lower, n_upper_grid_polar, n_lower_grid_polar, resonance_wavelengths = zip(*results_polar)
        tau_shells_polar   = np.array(tau_shells_polar)
        escape_probs_polar = np.array(escape_probs_polar)
        n_upper_grid_polar = np.array(n_upper_grid_polar)
        n_lower_grid_polar = np.array(n_lower_grid_polar)


        # wrap these in LineTransition objects that will go into the spectrum calculation
        line_transition_objects_eq = []
        line_transition_objects_polar = []
        line_transition_objects_total = []
        line_transition_objects = []
        #if True:
        print("Photospheric optical depths at t=",epoch, "for X_He", mass_fractions_polar[i])
        for j, line_wavelength in enumerate(resonance_wavelengths[0]):
            print(str(line_wavelength.to("nm").value) + " nm: tau_phot = ", tau_shells_polar[0,j])
            # ignore forbidden lines that are too weak and will not be visible
            if line_wavelength.to("nm").value > 2_000 or line_wavelength.to("nm").value < 300 \
                                or tau_shells_polar[0,j] <= 1e-8: continue
            '''if np.isclose(line_wavelength.to("nm").value, 1083.3, rtol=1e-3):
                idx_phot = np.argmin(np.abs(np.array(v_shells) - v_phots[i]))
                tau_1083_phot = tau_shells_polar[idx_phot,j]
                print("The optical depth of the 1083.3 nm line at t=", epoch, "is ", tau_1083_phot)
            '''#print("Escape probability for", line_wavelength.to("nm").value, "is", escape_probs[:,j])
            line_transition = LineTransition(
                                    (line_wavelength).to("cm").value,
                                    tau_shells_polar[:,j],#1e-12*np.ones_like(tau_shells_polar[:,j]),#, # equatorial ejecta #
                                    tau_shells_polar[:,j], # polar ejecta
                                    np.ones_like(escape_probs_eq[:,j]),#escape_probs[:,j], # equatorial
                                    escape_probs_polar[:,j], # polar
                                    v_shells, 
                                    g_upper[0][j], 
                                    g_lower[0][j], 
                                    n_upper_grid_polar[:,j], 
                                    n_lower_grid_polar[:,j]
                            )
            line_transition_objects.append(line_transition)
        polar_opening_angle = np.pi/3
        observer_inclination_angle: float = np.pi/8#np.deg2rad(22)
        # And a `Photosphere` object
        photosphere_polar = Photosphere(v_phot=(v_phots[i] * c).cgs.value, 
                                        v_max=(v_outs[i] * c).cgs.value,
                                        t_d=(epoch * u.day).cgs.value,
                                        continuum=continuum,
                                        line_list=line_transition_objects,
                                        polar_opening_angle=polar_opening_angle,
                                        observer_angle=observer_inclination_angle,
                                        T_phot_comoving=T_elec)
        photosphere_tot = Photosphere(v_phot=(v_phots[i] * c).cgs.value, 
                                        v_max=(v_outs[i] * c).cgs.value,
                                        t_d=(epoch * u.day).cgs.value,
                                        continuum=continuum,
                                        line_list=line_transition_objects,
                                        polar_opening_angle=np.pi,
                                        observer_angle=observer_inclination_angle,
                                        T_phot_comoving=T_elec)
        
        '''for (left, right) in [[6900, 12400]]:
            horizontal_grid = np.linspace(left, right, 100)
            f_max_grid = 5e-16*np.ones_like(horizontal_grid)
            f_min_grid = -1e-16*np.ones_like(horizontal_grid)
            ax.fill_between(horizontal_grid, f_max_grid, f_min_grid, fc='silver', alpha=0.25)
            ax.text(9_000, 3.5e-16,r"1$\mu$m feature", c='dimgray', ha='center', va='center')
            ax.vlines([left, right], ymin=-1e-16, ymax=5e-16, ec='silver', alpha=0.6)'''
        if True:
            nan_mask = ~np.isnan(spec_ep[:, 1])
            #ax.step(spec_ep[nan_mask,0], scale[i]*spec_ep[nan_mask,2]+ offsets[i], ls='-', color='darkgray', alpha=0.4, lw=0.75) #/fitted_cont.eval(wavelength_grid=spec_ep[:,0]) - i 
            ax.step(spec_ep[nan_mask,0], scale[i]*spec_ep[nan_mask,1]+ offsets[i], ls='-', color=aayush_colors[i], lw=0.75,
                                alpha=0.8, label=f'$t={epoch}$ days')
            
            # NOW the synthetic spectra
            full_wav_grid, spectrum_flux_tot = photosphere_tot.calc_spectrum(start_wav=3250 * u.AA)
            #full_wav_grid, lte_spectrum_flux = lte_photosphere.calc_spectrum(start_wav=3250 * u.AA)
            #exit()
            R_ph = (v_phots[i]*c * epoch * u.day).to("cm").value
            flux_scale_amplitude = ((1/R_ph)**2) * amplitude * 1e-20
            spectrum_flux_tot *= flux_scale_amplitude
            ax.plot(full_wav_grid, scale[i]*spectrum_flux_tot + offsets[i], #marker='s',
                                ls='--', c='k', alpha=0.7, lw=1.5)#aayush_colors[i]
            
            full_wav_grid_polar, spectrum_flux_polar = photosphere_polar.calc_spectrum(start_wav=3250 * u.AA)
            spectrum_flux_polar *= flux_scale_amplitude
            #ax.plot(full_wav_grid, scale[i]*spectrum_flux_polar+ offsets[i], #marker='s',
            #                    ls='-.', c='k', lw=1)
            # ,label=f"more physical model t={epoch}"
            
            #ax.plot(full_wav_grid, scale[i]*lte_spectrum_flux + offsets[i], marker='.',
            #                    ls='-', ms=1, c=aayush_colors[i], lw=1.)
            #    print(f"Line {res_lamb:.1f}nm
            #pcygni_line = lambda wav, vphot=v_phots[i], vout=v_outs[i]: blackbody_with_pcygnis(wav, tau_shells[0,:], resonance_wavelengths,
            #                            fitted_cont, t_0=(epoch * u.day).to('s'), v_out=vout, v_phot=vphot, ve=ve_s[i], display=False)
                                #environment=environment, states=SrII_states, level_occupancy=level_occupancy[:, -2:-1], A_rates=)
            #ax.plot(wavelength_grid, scale[i]*pcygni_line(wavelength_grid) + offsets[i], c='k', ls='-', lw=0.25)
            ax.fill_between(full_wav_grid, scale[i]*spectrum_flux_tot + offsets[i],
                    scale[i]*fitted_cont.eval(wavelength_grid=full_wav_grid) + offsets[i],
                                fc='#ebc3d4', alpha=0.45)
             
            #ax.fill_between(full_wav_grid, scale[i]*spectrum_flux_polar + offsets[i],
            #        scale[i]*fitted_cont.eval(wavelength_grid=full_wav_grid) + offsets[i],
            #                    fc='#ebc3d4', alpha=0.45) #ebc3d4
            
            #spectrum_residuals[k] += calc_spectrum_residuals(np.array(spec_ep), np.array(spectrum_flux), full_wav_grid, k)
            #ax.fill_between(wavelength_grid.value, scale[i]*pcygni_line(wavelength_grid) + offsets[i],
            #        scale[i]*fitted_cont.eval(wavelength_grid=wavelength_grid) + offsets[i],
            #                    fc='#ebc3d4', alpha=0.5) #ebc3d4
            # place text stating X(Sr) at an appropriate height
            desired_text_loc = 3_900 # i know, weird choice of number
            if epoch == 1.17:
                desired_text_loc = 6200
            valid_flux = ~np.isnan(spec_ep[:, 1])  # Mask for valid flux values
            valid_indices = np.where(valid_flux)[0]  # Indices of valid flux
            closest_index = valid_indices[np.argmin(np.abs(spec_ep[valid_indices, 0] - desired_text_loc))]
            loc_flux = spec_ep[closest_index, 1]

            ax.text(x=desired_text_loc, y=offsets[i] + loc_flux -0.1E-16, ha='left',
                        s=r'$X_{\rm{He}}=' + f'{mass_fractions_polar[i]*100:.1f} \%$', c=aayush_colors[i])#s=f"$t={epoch}$ days", c=colors[i])#
            ax.plot(wavelength_grid, scale[i]*fitted_cont.eval(wavelength_grid=wavelength_grid) + offsets[i],
                        ls='-', color='dimgray', #label=f"{T:.2f} $\pm$ {T_sigma:.2f}",
                        lw=0.5,)
            
            # overplot Swift-UVOT photometry
            if epoch == 0.92:
                swift_uvot_phot = np.array([[3431.4303172067657, 3.7387663382677025e-16, 5.4229879381201765e-17, 388.6973735941286],
                [2574.8106276298963, 2.5913688689382614e-16, 4.9462102531106275e-17, 343.14303172067656],
                [2224.2402575602873, 5.425938405527584e-17, 2.5380952908126773e-17, 246.58763318455547]])
                #wav = [2243.15, 2593.87, 3464.83]
                #y_flux = np.array([6.3e-17, 2.67e-16, 3.51e-16])
                #y_max = [7.64e-17, 3.18e-16, 4.03e-16]
                #y_err = np.array(y_max) - np.array(y_flux)
                #x_range = abs(np.array([1977, 2223, 3041]) - np.array(wav)) 
                ax.errorbar(swift_uvot_phot[:,0], scale[i]*swift_uvot_phot[:,1] + offsets[i], yerr=scale[i]*swift_uvot_phot[:,2], xerr=swift_uvot_phot[:,3], marker='o',
                                        c='mediumpurple', ls='', ms=3, capsize=2, alpha=0.7)
        # explain what the dotted and dashed lines are in the legend.
        legend_elements = [Patch(facecolor='#ebc3d4', ec='none', alpha=0.45, label='Polar Ejecta Only'),
                           #Line2D([0], [0], ls='-.', c='k', lw=1, label="Polar Ejecta Only"),
                           Line2D([0], [0], ls="--", c='mediumpurple', lw=1.5, alpha=0.6, label="Full Spherical Ejecta"),
                           ]
        plt.legend(handles=legend_elements, loc='upper right')
        #print("Reached here!")
        #if i >= 1:
        #    break

    #plt.ylim(top=4.7E-16, bottom=0)
    plt.ylim(top=7E-16)
    #plt.xlim(left=3500, right=23000)
    #plt.xscale('log')
    #ax.set_xticks([4000, 6000, 10000, 14000, 20000], [4000, 6000, 10000, 14000, 20000])
    #ax.set_yticks([], [])
    plt.xlabel("Wavelength [$\mathrm{\AA}$]")
    plt.ylabel("Flux - Scaled and Offset") # [erg cm$^{-2}$ s$^{-1}$ $\mathrm{\AA}^{-1}$ ]
    plt.tight_layout()
    plt.savefig("helium_fitted_profiles.png")
    #photosphere_tot.visualize_polar_region()
    #plt.savefig("polar_orient2.png")
    plt.show()

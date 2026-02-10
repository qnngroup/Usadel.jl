import numpy as np 
import matplotlib.pyplot as plt
import scipy.constants as const
from scipy.optimize import fsolve

PHI0 = const.physical_constants['mag. flux quantum'][0]
mu0 = const.mu_0
kb = const.Boltzmann
hbar = const.hbar
h = const.h
e = const.e

tc = 10.7 # K
R_n = 740 # Ohm
diff = 0.6e-4 #m^2/s
d = 5e-9 # m
a_0 = 10e-9# m
xi = 5e-9

def ic_cab(t, tc, R_n, a_0, diff, d, w, xi=5e-9, coeff=2.1):
    '''
    Critical current predicted for a wire with grains modeled as a JJ array
    Modified from the usual Ambegaokar-Baratoff equation by Clem et al.
    
    :param t: operating temperature [K]
    :param tc: material critical temperature [K]
    :param R_n: normal-state sheet resistance [Ohm/sq]
    :param a_0: effective grain size [m]
    :param diff: diffusion coefficient [m^2/s]
    :param d: film thickness [m]
    :param w: wire width [m]
    :param xi: coherence length [m]
    :param coeff: gap/critical temperature coefficient (Delta = kB * coeff * T_c)
    '''
    return i0_ab(t, tc, R_n, coeff)*g(t, tc, R_n, a_0, diff, d, xi, coeff) * w/a_0

def g(t, tc, R_n, a_0, diff, d, xi=5e-9, coeff=2.1):
    '''
    Clem et al.'s modification prefactor to Ambegaokar-Baratoff relation
    
    :param t: operating temperature [K]
    :param tc: material critical temperature [K]
    :param R_n: normal-state sheet resistance [Ohm/sq]
    :param a_0: effective grain size [m]
    :param diff: diffusion coefficient [m^2/s]
    :param d: film thickness [m]
    :param xi: coherence length [m]
    :param coeff: gap/critical temperature coefficient (Delta = kB * coeff * T_c)
    '''
    epsilon = josephson_coupling_energy(t, tc, R_n, a_0, diff, d, xi, coeff)
    cos_eval = cos_maxphi(t, tc, R_n, a_0, diff, d, xi, coeff)
    f_square = 1 - epsilon*(1- cos_eval)
    maxphi = np.arccos(cos_eval)
    return f_square*np.sin(maxphi)

def g_of_epsilon(epsilon):
    cosphi_epsilon = (np.sqrt(1-2*epsilon+9*epsilon**2) - 1 + epsilon)/(4*epsilon)
    f_square = 1 - epsilon*(1-cosphi_epsilon)
    maxphi = np.arccos(cosphi_epsilon)
    return f_square*np.sin(maxphi)

def i0_ab(t, tc, R_n, coeff=2.1):
    '''
    Ambegaokar-Baratoff relation for temperature dependence of JJ critical current
    
    :param t: operating temperature [K]
    :param tc: material critical temperature [K]
    :param R_n: normal-state sheet resistance [Ohm/sq]
    :param coeff: gap/critical temperature coefficient (Delta = kB * coeff * T_c)
    '''
    return np.pi*gap(t, tc, coeff)/(2*e*R_n)*np.tanh(gap(t, tc, coeff)/(2*kb*t))

def cos_maxphi(t, tc, R_n, a_0, diff, d, xi=5e-9, coeff=2.1):
    epsilon = josephson_coupling_energy(t, tc, R_n, a_0, diff, d, xi, coeff)
    return  (np.sqrt(1-2*epsilon+9*epsilon**2) - 1 + epsilon)/(4*epsilon)

def josephson_coupling_energy(t, tc, R_n, a_0, diff, d, xi=5e-9, coeff=2.1):
    '''
    Energy associated with the Josephson coupling between two grains (at arbitrary temperature)
    '''
    field_dep = (hc(t, xi)/h0(xi))**2
    return jcoupling_0(R_n, a_0, tc, diff, d) * gap(t, tc, coeff)/gap_0(tc, coeff) * np.tanh(gap(t, tc, coeff)/(2*kb*tc))/field_dep

def jcoupling_0(R_n, a_0, tc, diff, d):
    '''
    Energy associated with the Josephson coupling between two grains (at 0 K temperature)
    '''
    return 2.93*hbar*kb/(e**2*gamma(diff, R_n, d)*tc*rho_n(R_n, d)*a_0**2)

def gap(t, tc, coeff=2.1):
    '''
    BCS equation for gap at arbitrary temperature
    
    :param t: operating temperature [K]
    :param tc: critical temperature [K]
    :param coeff: phenomenological coefficient. 1.76 standard BCS value, 2.1 measured val. for NbN
    '''
    return gap_0(tc, coeff)*np.tanh(coeff*np.sqrt(tc/t -1))

def gap_0(tc, coeff=2.1):
    '''
    BCS equation for gap at 0 K
    
    :param t: operating temperature [K]
    :param tc: critical temperature [K]
    :param coeff: phenomenological coefficient. 1.76 standard BCS value, 2.1 measured val. for NbN
    '''
    return coeff*kb*tc

def gamma(diff, R_n, d):
    '''
    Actually not 100% sure. Surface tension energy? Probably?
    '''
    return (2*np.pi**2/3)*N_0(diff, R_n, d)*kb**2

def rho_n(Rn, d):
    '''
    Resistivity
    
    :param Rn: sheet resistance [Ohm]
    :param d: film thickness [m]
    '''
    return Rn*d

def h0(xi):
    '''
    zero-temperature upper critical field, with usual relation to coherence length
    
    :param xi: coherence length [m]
    '''
    #return np.sqrt(4*np.pi*N_0(diff, R_n, d)*gap_0(tc, coeff=2.1)**2) 
    return PHI0/(2* np.pi* xi**2)

def hc(t, xi):
    '''
    arbitrary-temperature upper critical field, with usual relation to coherence length
    '''
    #return h0(tc, diff, R_n, d)*(1-(t/tc)**2)
    return h0(xi)*(1-(t/tc)**2)

def N_0(diff=0.6*(1e-2)**2, R_n=260, d=5e-9):
    '''
    electron fermi level DOS from diffusivity, sheet resistance, film thickness
    '''
    return 1/(2*e**2*diff*R_n*d)

"""def coherence_length(t, tc, diff, R_n, d, coeff=2.1):
    gap_t = gap(t, tc, coeff)
    hc_t = hc(t, tc, diff, R_n, d)
    numerator = np.pi**2 * hbar * gap_t**2
    denominator = 4*e**2*kb*tc*rho_n(R_n, d)*hc_t**2 
    return np.sqrt(numerator/denominator)"""

def find_e0(R_n, a_0_guess, tc, diff, d, jc0):
    '''
    Clem et al. formula for finding Josephson coupling energy given a guess for grain size

    not tested, use at your own risk!
    '''
    e0_guess = jcoupling_0(R_n, a_0_guess, tc, diff, d)
    def rhs(R_n, d, jc0, tc):
        return 0.382 * hbar*rho_n(R_n, d)*jc0**2/(kb*gamma(diff, R_n, d)*tc**3)
    
    to_solve = lambda e0: e0*g_of_epsilon(e0)**2 - rhs(R_n, d, jc0, tc)
    roots = fsolve(to_solve, e0_guess)
    return roots

def find_a0(e0, diff, R_n, d, tc):
    '''
    Clem et al. formula to self-consistently find grain size, given Josephson coupling energy

    not tested, use at your own risk!
    '''
    return np.sqrt(2.93*hbar*kb/(e**2*gamma(diff, R_n, d)*e0*tc*rho_n(R_n, d)))

def a_x(diff, R_n, d):
    '''
    Clem et al. formula for minimum grain size below which Jc should be independent of grain size
    '''
    return 1.71*np.sqrt(hbar*kb/(gamma(diff, R_n, d)*tc*e**2*rho_n(R_n, d)))

def ic_grainzero(diff, R_n, d, tc, w):
    return 0.881*np.sqrt(kb*gamma(diff, R_n, d)*tc**3/(hbar*rho_n(R_n, d)))*(w*d)

"""print(f'JJ coupling en. guess: {jcoupling_0(R_n, a_0, tc, diff, d)}')
e0 = find_e0(R_n, a_0, tc, diff, d, 1e9)[0]
print(e0)
#a_0 = find_a0(e0, diff, R_n, d, tc)
print(a_0*1e9)
print(f'ax: {a_x(diff, R_n, d)}')
print(f'ic at a0=0: {ic_grainzero(diff, R_n, d, tc, 30e-9)}')
print(f'gamma: {gamma(diff, R_n, d)}')"""

"""ts = np.linspace(0.3, 8, 100)
plt.plot(ts, ic_cab(ts, tc, R_n, a_0/2, diff, d, 30e-9)*1e6, label=f'a0: {a_0/2}')
plt.plot(ts, ic_cab(ts, tc, R_n, a_0, diff, d, 30e-9)*1e6, label=f'a0: {a_0}')
plt.plot(ts, ic_cab(ts, tc, R_n, a_0*2, diff, d, 30e-9)*1e6, label=f'a0: {a_0*2}')
#plt.plot(ts, i0_ab(ts, tc, R_n)*30e-9/a_0)
#plt.yscale('log')
plt.legend()
plt.show()"""

"""plt.plot(ts, coherence_length(ts, tc, diff, R_n, d)*np.sqrt(2))
plt.show()"""
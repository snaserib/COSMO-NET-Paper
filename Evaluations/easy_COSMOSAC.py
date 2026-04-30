import cCOSMO
import numpy as np
import os
import timeit
import pandas as pd

LoT_CSAC2002 = ['B3LYP/6-31G(d,p)',
                'B3LYP/6-31G(2d,p)',
                'B3LYP/6-311G(d,p)',
                'B3LYP/6-31G+(d,p)',
                'wb97xd/6-31G(d,p)',
                'wb97xd/6-31G(2d,p)',
                'wb97xd/6-31G+(d,p)']

LoT_CSAC2010 = ['B3LYP/6-31G(d,p)',
                'B3LYP/6-31G(2d,p)',
                'B3LYP/6-311G(d,p)',
                'B3LYP/6-31G+(d,p)']

here = os.path.abspath(os.path.dirname(__file__))

def calc_LNAC(method, dbname, dbpath, comppath, names, composition, T):
    db = cCOSMO.DelawareProfileDatabase(comppath, dbpath)
    # Add the fluids we want into the database
    for name in names:
        iden = db.normalize_identifier(name)
        db.add_profile(iden)

    assert(len(names) == len(composition))
    if method == 'COSMOSAC-2002':
        COSMO = cCOSMO.COSMO1(names, db)
        consts = COSMO.get_mutable_COSMO_constants()
        if dbname == 'B3LYP/6-31G(d,p)':
            consts.c_hb        = 55946   # [kcal A^4 /(mol*e^2)]
            f_pol = 0.7217
            a_eff = 6.4547  # [A^2]
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4) # [kcal A^4 /(mol*e^2)]
            consts.AEFFPRIME   = a_eff  # [A^2]
        elif dbname == 'B3LYP/6-31G(2d,p)':
            consts.c_hb = 64916
            f_pol = 0.7167
            a_eff = 6.5490
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        elif dbname == 'B3LYP/6-311G(d,p)':
            consts.c_hb = 50276
            f_pol = 0.7227
            a_eff = 6.3460
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        elif dbname == 'B3LYP/6-31G+(d,p)':
            consts.c_hb = 34380
            f_pol = 0.6992
            a_eff = 5.8661
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        elif dbname == 'wb97xd/6-31G(d,p)':
            consts.c_hb = 50060
            f_pol = 0.7344 
            a_eff = 6.5232
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        elif dbname == 'wb97xd/6-31G(2d,p)':
            consts.c_hb = 57439
            f_pol = 0.7223
            a_eff = 6.3815
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        elif dbname == 'wb97xd/6-31G+(d,p)':
            consts.c_hb = 32878
            f_pol = 0.7064
            a_eff = 5.7778
            consts.alpha_prime = (0.3 * f_pol * a_eff **(1.5))/(2.395e-4)
            consts.AEFFPRIME   = a_eff
        else:
            raise ValueError('Invalid database name for COSMOSAC-2002: ' + dbname)

    elif method in ['COSMOSAC-2010','COSMOSAC-dsp']:
        COSMO = cCOSMO.COSMO3(names, db)
        consts = COSMO.get_mutable_COSMO_constants()
        if dbname == 'B3LYP/6-31G(d,p)':
            consts.AEFFPRIME = 6.4547   #  [A^2]
            consts.c_OH_OH   = 4900.06  # [kcal A^4/(mol e^2)]
            consts.c_OT_OT   = 1378.62  # [kcal A^4 /(mol e^2)]
            consts.c_OH_OT   = 4211.67  # [kcal A^4 /(mol e^2)]
            consts.A_ES      = 5501.09  # [kcal A^4 /(mol e^2)]
            consts.B_ES      = 1.8822e8 # [kcal A^4 K^2/(mol e^2)]
        elif dbname == 'B3LYP/6-31G(2d,p)':
            consts.AEFFPRIME = 6.5490
            consts.c_OH_OH   = 5970.49
            consts.c_OT_OT   = 1479.21
            consts.c_OH_OT   = 4919.38
            consts.A_ES      = 6668.44
            consts.B_ES      = 1.5301e8
        elif dbname == 'B3LYP/6-311G(d,p)':
            consts.AEFFPRIME = 6.3460
            consts.c_OH_OH   = 4514.29
            consts.c_OT_OT   = 1283.33
            consts.c_OH_OT   = 3926.52
            consts.A_ES      = 5822.07
            consts.B_ES      = 1.3981e8
        elif dbname == 'B3LYP/6-31G+(d,p)':
            consts.AEFFPRIME = 5.8661
            consts.c_OH_OH   = 2487.23
            consts.c_OT_OT   = 1181.26
            consts.c_OH_OT   = 2272.73
            consts.A_ES      = 4869.68
            consts.B_ES      = 8.1138e8
        else:
            raise ValueError('Invalid database name for COSMOSAC-2010: ' + dbname)

        # Specialize for 2010, no dispersive contribution, but residual and combinatorial
        if method  == 'COSMOSAC-2010':
            return COSMO.get_lngamma_comb(T, composition) + COSMO.get_lngamma_resid(T, composition)
    else:
        raise ValueError('Invalid method: ' + method)

    # If we haven't already returned, then do the calculation of ln(gamma)
    return COSMO.get_lngamma(T, composition)

def calc_kow(method, dbname, dbpath, comppath, comp, T):
    water_inchikey   = "XLYOFNOQVPJJNP-UHFFFAOYSA-N"
    octanol_inchikey = "KBPLFHHGFOOTCA-UHFFFAOYSA-N"
    comps = [comp, water_inchikey, octanol_inchikey]
    z_wr = np.array([1e-14, 1.0 * (1 - 1e-14), 0.0])
    z_or = np.array([1e-14, 0.275 * (1 -1e-14), 0.725 * (1 -1e-14)])
    lng_wr = calc_LNAC(method = method, dbname = dbname, dbpath = dbpath, comppath = comppath, names = comps, composition = z_wr, T = T)
    lng_or = calc_LNAC(method = method, dbname = dbname, dbpath = dbpath, comppath = comppath, names = comps, composition = z_or, T = T)
    logk = np.log10(8.67 * np.exp(lng_wr[0])/(55.5 * np.exp(lng_or[0])))
    return logk

from scipy import optimize

# Constants
kb = 1.3806488e-23  # [J/K] Boltzman's constant
Na = 6.022142e23  # [mol-1] Avogadro's Number
R = Na * kb    # [J mol-1 K-1] Ideal gas constant

def solubility_ACT(T, tf, hf, dCp, method, API, Solvent, dbpath, comppath, dbname='B3LYP/6-31G(d,p)'):
    def func(LNx, T, T_fus, dH_fus, dCp):
        #print(x)
        if method == 'COSMOSAC-2002':
            ln_gamma = calc_LNAC(T = T, dbname=dbname, dbpath=dbpath, comppath=comppath, names=[API,Solvent], composition = [np.exp(LNx), 1-np.exp(LNx)], method=method)[0]
        elif method == 'COSMOSAC-2010':
            ln_gamma = calc_LNAC(T = T, dbname=dbname, dbpath=dbpath, comppath=comppath, names=[API,Solvent], composition = [np.exp(LNx), 1-np.exp(LNx)], method=method)[0]
        elif method == 'COSMOSAC-dsp':
            ln_gamma = calc_LNAC(T = T, dbname=dbname, dbpath=dbpath, comppath=comppath, names=[API,Solvent], composition = [np.exp(LNx), 1-np.exp(LNx)], method=method)[0]
        #print(ln_gamma)
        return LNx + ln_gamma + dH_fus/R * (1/T - 1/T_fus) + dCp/R * (np.log(T_fus / T)- T_fus/T + 1)
    LNx_min = -14
    f_min = func(LNx_min, T, tf, hf, dCp)
    LNx_max = -1e-10
    for xx in np.linspace(-6, 0, 10):
       f_max = func(xx, T, tf, hf, dCp)
       if f_min * f_max <0:
           LNx_max = xx
           break
       else:
           LNx_min = xx
           f_min = f_max
    if (f_max * f_min) < 0:
        root = optimize.brentq(func, LNx_min, LNx_max, args=(T, tf, hf, dCp))
    else:
        root = optimize.newton(func, -14, args=(T, tf, hf, dCp))
    return np.exp(root)
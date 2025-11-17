import CoolProp.CoolProp as CP
import numpy as np
import math
import pandas as pd


# === A. CoolProp Wrapper ===

# Basic thermal prop of Ref

def calculate_cp_Ref(temperature, pressure, Ref):
    return CP.PropsSI('C', 'T', temperature + 273.15, 'P', ((pressure + 1) * 1e5), Ref) / 1000  # Convert J/kg-K to kJ/kg-K+

def calculate_cp_xin_Ref(temperature, quality, Ref):
    return CP.PropsSI('C', 'T', temperature + 273.15, 'Q', quality, Ref) / 1000  # Convert J/kg-K to kJ/kg-K+

#def calculate_cp_Ref_Pump(temperature, enthalpy, Ref):
#    return CP.PropsSI('C', 'T', temperature + 273.15, 'H', enthalpy, Ref) / 1000  # Convert J/kg-K to kJ/kg-K+

def calculate_viscosity_Ref(temperature, pressure, Ref):
    return CP.PropsSI('V', 'T', temperature + 273.15, 'P', ((pressure + 1) * 1e5), Ref)

def calculate_viscosity_xin_Ref(temperature, quality, Ref):
    return CP.PropsSI('V', 'T', temperature + 273.15, 'Q', quality, Ref)

def calculate_prandtl_Ref(temperature, pressure, Ref):
    cp = CP.PropsSI('C', 'T', temperature + 273.15, 'P', (pressure + 1) * 1e5, Ref)
    mu = CP.PropsSI('V', 'T', temperature + 273.15, 'P', (pressure + 1) * 1e5, Ref)
    k = CP.PropsSI('L', 'T', temperature + 273.15, 'P', (pressure + 1) * 1e5, Ref)
    return (cp * mu) / k

def calculate_prandtl_xin_Ref(temperature, quality, Ref):
    cp = CP.PropsSI('C', 'T', temperature + 273.15, 'Q', quality, Ref)
    mu = CP.PropsSI('V', 'T', temperature + 273.15, 'Q', quality, Ref)
    k = CP.PropsSI('L', 'T', temperature + 273.15, 'Q', quality, Ref)
    return (cp * mu) / k

def calculate_prandtl_Ref_liq(temperature, Ref):
    cp = CP.PropsSI('C', 'T', temperature + 273.15, 'Q', 0, Ref)
    mu = CP.PropsSI('V', 'T', temperature + 273.15, 'Q', 0, Ref)
    k = CP.PropsSI('L', 'T', temperature + 273.15, 'Q', 0, Ref)
    return (cp * mu) / k

def calculate_enthalpy_Ref_inlet(temperature, quality, Ref):
    return CP.PropsSI('H', 'T', temperature + 273.15, 'Q', quality, Ref) / 1000  # Convert from J/kg to kJ/kg

def calculate_enthalpy_Ref_liquid(temperature, Ref):
    return CP.PropsSI('H', 'T', temperature + 273.15, 'Q', 0, Ref) / 1000  # Convert from J/kg to kJ/kg

def calculate_enthalpy_Ref_gas(temperature, Ref):
    return CP.PropsSI('H', 'T', temperature + 273.15, 'Q', 1, Ref) / 1000  # Convert from J/kg to kJ/kg

def calculate_thermal_conductivity_Ref(temperature, Ref):
    return CP.PropsSI('L', 'T', temperature + 273.15, 'Q', 0, Ref)

def calculate_thermal_conductivity_xin_Ref(temperature, quality, Ref):
    return CP.PropsSI('L', 'T', temperature + 273.15, 'Q', quality, Ref)

def calculate_rho_l_Ref(temperature, Ref):
    return CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 0, Ref)  # Density of liquid

def calculate_rho_v_Ref(temperature, Ref):
    return CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 1, Ref)  # Density of vapor

def calculate_mu_l_Ref(temperature, Ref):
    return CP.PropsSI('V', 'T', temperature + 273.15, 'Q', 0, Ref)

def calculate_mu_v_Ref(temperature, Ref):
    return CP.PropsSI('V', 'T', temperature + 273.15, 'Q', 1, Ref)

# Basic thermal prop of Water

def calculate_density_water(T):
    return CP.PropsSI('D', 'T', T + 273.15, 'Q', 0, 'Water')

def calculate_cp_water(T):
    return CP.PropsSI('C', 'T', T + 273.15, 'Q', 0, 'Water') / 1000

def calculate_viscosity_water(temperature):
    return CP.PropsSI('V', 'T', temperature + 273.15, 'Q', 0, 'Water')

def calculate_thermal_conductivity_water(temperature):
    return CP.PropsSI('L', 'T', temperature + 273.15, 'Q', 0, 'Water')

def calculate_prandtl_water(temperature):
    cp = CP.PropsSI('C', 'T', temperature + 273.15, 'Q', 0, 'Water')
    mu = CP.PropsSI('V', 'T', temperature + 273.15, 'Q', 0, 'Water')
    k = CP.PropsSI('L', 'T', temperature + 273.15, 'Q', 0, 'Water')
    return (cp * mu) / k

# Enthalpy and specific volume

def calculate_enthalpy_phase_change(temperature, Ref):
    enthalpy_g = CP.PropsSI('H', 'T', temperature + 273.15, 'Q', 1, Ref) / 1000
    enthalpy_f = CP.PropsSI('H', 'T', temperature + 273.15, 'Q', 0, Ref) / 1000
    h_fg = enthalpy_g - enthalpy_f
    return h_fg

def calculate_specific_volumes(temperature, Ref):
    v_g = 1 / CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 1, Ref)
    v_f = 1 / CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 0, Ref)
    v_fg = v_g - v_f
    return v_fg

def calculate_specific_volume_liq(temperature, Ref):
    return 1 / CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 0, Ref)

def calculate_specific_volume_gas(temperature, Ref):
    return 1 / CP.PropsSI('D', 'T', temperature + 273.15, 'Q', 1, Ref)

# Tsat

def calculate_Tsat(pressure, quality, Ref):
    if quality > 1:
        return 0
    else:
        return CP.PropsSI('T', 'P', ((pressure + 1)  * 1e5), 'Q', quality, Ref) -273.15

# x_in

def calculate_x_in(Q_pre, MassFlowRate, Cp, Tsat, Tout, h_fg_pump):
    if Q_pre <= 0:
        return 1
    else:
        x_in = (Q_pre - (MassFlowRate / 3600) * Cp * (Tsat - Tout)) / ((MassFlowRate / 3600) * h_fg_pump)
        if x_in >= 1:
            return 1
        else:
            return x_in

# Define a function to calculate Saturated Temperature from Refrigerant inlet pressure
def calculate_Ts(pressure, Ref):
    return CP.PropsSI('T', 'P', ((pressure + 1)  * 1e5), 'Q', 0, Ref) - 273.15

#Boiling
def boiling_regime(value):
    return 'nucleate' if value >= 0.00015 else 'convection'

# === B. Plate geometry ===

def calc_geometry(params):
    L_p = ((466/1000) - params['D_p'])
    W_p = ((50/1000) + params['D_p'])
    gamma_plate = (2 * math.pi * params['b']) / params['lambda']
    phi_plate = (1 / 6) * (1 + math.sqrt(1 + gamma_plate ** 2) + 4 * math.sqrt(1 + (gamma_plate ** 2 / 2)))
    #N_cp = round((params['N'] - 1) / 2,0)
    N_cp = 11
    D_h = (2 * params['b'] / phi_plate)
    A_ch = (params['b'] * W_p)
    A_p = (W_p * L_p)
    A_e = A_p * (params['N'] - 2)
    return A_p, A_e, A_ch, D_h, gamma_plate, L_p, N_cp


# === C. Helper Calculations ===

def calculate_LMTD(T_hot_in, T_hot_out, T_sat):
    delta_T1 = T_sat - T_hot_in
    delta_T2 = T_sat - T_hot_out
#    if delta_T1 == delta_T2 or delta_T1 <= 0 or delta_T2 <= 0:
 #       return (delta_T1 + delta_T2) / 2  # Handle equal or invalid temperatures
    return (delta_T1 - delta_T2) / np.log(delta_T1 / delta_T2)

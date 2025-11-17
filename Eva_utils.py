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
        return 0
    else:
        x_in = (Q_pre - (MassFlowRate / 3600) * Cp * (Tsat - Tout)) / ((MassFlowRate / 3600) * h_fg_pump)
        if x_in >= 1:
            return 1
        elif x_in <= 0:
            return 0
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
    delta_T1 = T_hot_in - T_sat
    delta_T2 = T_hot_out - T_sat
#    if delta_T1 == delta_T2 or delta_T1 <= 0 or delta_T2 <= 0:
 #       return (delta_T1 + delta_T2) / 2  # Handle equal or invalid temperatures
    return (delta_T1 - delta_T2) / np.log(delta_T1 / delta_T2)

"""
def calculate_mass_flow_rate(LPM, density):
    return (LPM / 60) * (density / 1000)


def calculate_energy(m_dot, cp_val, T_in, T_out):
    return m_dot * cp_val * abs(T_in - T_out)


def calculate_heat_flux(Q, A):
    return Q / A


def calculate_x_in(Q_pre, m_dot_ref, cp_val, Tsat, T_pump, h_fg_val):
    if Q_pre <= 0:
        return 0
    q_dot = Q_pre * 1000  # Convert kW to W
    h_subcool = cp_val * (Tsat - T_pump)
    x_in = (q_dot - m_dot_ref * h_subcool) / (m_dot_ref * h_fg_val)
    print(
        f"Debug x_in: Q_pre={Q_pre}, m_dot_ref={m_dot_ref}, cp_val={cp_val}, Tsat={Tsat}, T_pump={T_pump}, h_fg_val={h_fg_val}, x_in={x_in}")
    if x_in < 0 or x_in > 1 or np.isnan(x_in):
        print(f"không hợp lệ: x_in={x_in} is not in [0, 1] or is NaN")
        return 0  # Return 0 for invalid x_in
    return x_in


def calculate_x_out(Q_eva_w, m_dot_ref, h_in, h_l, h_v):
    if np.isnan(h_in) or np.isnan(h_l) or np.isnan(h_v):
        print(f"không hợp lệ: Invalid inputs for x_out: h_in={h_in}, h_l={h_l}, h_v={h_v}")
        return 0
    h_out = (Q_eva_w * 1000 / m_dot_ref) + h_in  # Q_eva_w in kW, convert to W
    x_out = (h_out - h_l) / (h_v - h_l)
    if x_out < 0 or x_out > 1 or np.isnan(x_out):
        print(f"không hợp lệ: x_out={x_out} is not in [0, 1] or is NaN")
        return 0
    return x_out


def calculate_h_ref(U, h_water, t_plate_mm, k_plate):
    R_bphe = (t_plate_mm / 1000) / k_plate
    return 1 / ((1 / U) - (1 / h_water) - R_bphe)


def calculate_U(Q, LMTD, A_p, N):
    return (Q * 1000) / (LMTD * A_p * (N - 2))


def calculate_LMTD(T_hot_in, T_hot_out, T_cold):
    delta_T1 = T_hot_in - T_cold
    delta_T2 = T_hot_out - T_cold
    if delta_T1 == delta_T2 or delta_T1 <= 0 or delta_T2 <= 0:
        return (delta_T1 + delta_T2) / 2  # Handle equal or invalid temperatures
    return (delta_T1 - delta_T2) / np.log(delta_T1 / delta_T2)


def calculate_h_water(k, D_h, Re, Pr, mu_mean, mu_wall):
    return 0.2434 * (k / D_h) * (Re ** 0.78) * (Pr ** (1 / 3)) * ((mu_mean / mu_wall) ** 0.25)


def calculate_Re(G, D_h, mu):
    return G * D_h / mu


def calculate_G(m_dot, A_ch):
    return m_dot / A_ch


def calculate_Xtt(x, rho_l, rho_v, mu_l, mu_v):
    if x <= 0 or x >= 1:
        return 0  # Avoid division by zero
    return ((1 - x) / x) ** 0.9 * (rho_v / rho_l) ** 0.5 * (mu_l / mu_v) ** 0.1


def calculate_Bo(heat_flux, G, h_fg):
    if G == 0 or h_fg == 0:
        return 0  # Avoid division by zero
    return heat_flux / (G * h_fg)


def calculate_boiling_regime(BoXtt):
    return np.where(BoXtt > 0.00015, 'nucleate', 'convection')


def calculate_pressure_drops(G, x_in, x_out, rho_l, rho_v, v_fg, v_m, u_m, D_h, L_p, P_in, P_out):
    x_mean = (x_in + x_out) / 2
    DeltaX = abs(x_out - x_in)
    rho_m = 1 / ((x_mean / rho_v) + ((1 - x_mean) / rho_l))
    DeltaPg = 9.81 * L_p * rho_m  # Gravity pressure drop
    DeltaPa = v_fg * (G ** 2) * DeltaX  # Acceleration pressure drop
    DeltaPp = 1.5 * ((u_m ** 2) / (2 * v_m))  # Port pressure drop
    DeltaPt = (P_in - P_out) * 1e5  # Total pressure drop in Pa
    DeltaPf = DeltaPt - DeltaPg - DeltaPa - DeltaPp  # Friction pressure drop
    if DeltaPf <= 0:
        DeltaPf = 0  # Ensure non-negative friction pressure drop
    f = DeltaPf * (D_h / L_p) * (rho_m / (2 * (G ** 2))) if G != 0 else 0
    return DeltaPg, DeltaPa, DeltaPp, DeltaPf, f, rho_m
"""

# === D. Main DataFrame Processing ===


"""
def process_evaporator_dataframe(df, plate_params, fluid='R134a', t_plate_mm=0.3, k_plate=16.2):
    try:
        # Convert Series to DataFrame if necessary
        if isinstance(df, pd.Series):
            df = df.to_frame().T  # Convert Series to DataFrame with one row
            print("Converted input Series to DataFrame with one row")

        # Validate input DataFrame
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame or Series")

        if df.empty:
            raise ValueError("Input DataFrame is empty")

        required_columns = [
            'Eva_Water_T_in', 'Eva_Water_T_out', 'Cond_Water_T_in', 'Cond_Water_T_out',
            'Hot_Water_LPM', 'Chilled_Water_LPM', 'Ref_mass_flow_kgph', 'Pump_P_out',
            'Preheater_T_in', 'Q_pre_kW', 'Eva_Ref_T_in', 'Eva_Ref_T_out', 'Eva_Ref_P_in', 'Eva_Ref_P_out'
        ]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        # Ensure all required columns are numeric and handle NaN values
        for col in required_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            if df[col].isna().any():
                raise ValueError(f"Column {col} contains NaN or non-numeric values")

        # Validate t_eva_w_mean before CoolProp calls
        df['t_eva_w_mean'] = (df['Eva_Water_T_in'] + df['Eva_Water_T_out']) / 2
        if df['t_eva_w_mean'].isna().any():
            raise ValueError("t_eva_w_mean contains NaN values, check Eva_Water_T_in and Eva_Water_T_out")
        if not isinstance(df['t_eva_w_mean'], pd.Series):
            df['t_eva_w_mean'] = pd.Series(df['t_eva_w_mean'], index=df.index)

        # Calculate plate geometry
        A_p, A_e, A_ch, D_h, gamma_plate, L_p = calc_geometry(plate_params)

        # Evaporator water calculations
        df['Density_eva_w'] = df['t_eva_w_mean'].apply(lambda T: rho('Water', T=T, P=1))
        df['M_eva_w'] = calculate_mass_flow_rate(df['Hot_Water_LPM'], df['Density_eva_w'])
        df['Cp_eva_w'] = df['t_eva_w_mean'].apply(lambda T: cp('Water', T=T, P=1))
        df['Q_eva_w'] = calculate_energy(df['M_eva_w'], df['Cp_eva_w'], df['Eva_Water_T_in'], df['Eva_Water_T_out'])
        df['HeatFlux'] = calculate_heat_flux(df['Q_eva_w'], A_e)

        # Condenser water calculations
        df['t_cond_w_mean'] = (df['Cond_Water_T_in'] + df['Cond_Water_T_out']) / 2
        if df['t_cond_w_mean'].isna().any():
            raise ValueError("t_cond_w_mean contains NaN values, check Cond_Water_T_in and Cond_Water_T_out")
        if not isinstance(df['t_cond_w_mean'], pd.Series):
            df['t_cond_w_mean'] = pd.Series(df['t_cond_w_mean'], index=df.index)
        df['Density_cond_w'] = df['t_cond_w_mean'].apply(lambda T: rho('Water', T=T, P=1))
        df['M_cond_w'] = calculate_mass_flow_rate(df['Chilled_Water_LPM'], df['Density_cond_w'])
        df['Cp_cond_w'] = df['t_cond_w_mean'].apply(lambda T: cp('Water', T=T, P=1))
        df['Q_cond_w'] = calculate_energy(df['M_cond_w'], df['Cp_cond_w'], df['Cond_Water_T_in'],
                                          df['Cond_Water_T_out'])

        # Energy balance
        df['Energy_Difference'] = df['Q_cond_w'] - df['Q_eva_w']
        df['Energy_blance'] = abs(df['Energy_Difference']) / df['Q_eva_w']

        # Refrigerant calculations
        df['Tsat_pump'] = df['Pump_P_out'].apply(lambda P: Tsat(fluid, P))
        if df['Tsat_pump'].isna().any():
            raise ValueError("Tsat_pump contains NaN values, check Pump_P_out")
        df['h_fg_pump'] = df['Pump_P_out'].apply(lambda P: h_fg(fluid, P))
        if df['h_fg_pump'].isna().any():
            raise ValueError("h_fg_pump contains NaN values, check Pump_P_out")
        df['Cp_R134a_Pump'] = df.apply(lambda row: cp(fluid, T=row['Preheater_T_in'], P=row['Pump_P_out']), axis=1)
        df['m_dot_ref'] = df['Ref_mass_flow_kgph'] / 3600
        df['x_in'] = df.apply(
            lambda row: calculate_x_in(row['Q_pre_kW'], row['m_dot_ref'], row['Cp_R134a_Pump'], row['Tsat_pump'],
                                       row['Preheater_T_in'], row['h_fg_pump']), axis=1)
        df['Tsat'] = df.apply(lambda row: Tsat(fluid, row['Eva_Ref_P_in']), axis=1)
        df['T_ref_mean'] = (df['Eva_Water_T_in'] + df['Eva_Water_T_out']
                             + df['Eva_Ref_T_in'] + df['Eva_Ref_T_out']) / 2
        df['h_in'] = df.apply(lambda row: h(fluid, T=row['Eva_Ref_T_in'], Q=row['x_in']), axis=1)
        df['h_l'] = df['Tsat'].apply(lambda T: h(fluid, T=T, Q=0))
        df['h_v'] = df['Tsat'].apply(lambda T: h(fluid, T))
        df['x_out'] = df.apply(
            lambda row: calculate_x_out(row['Q_eva_W'], row['m_dot_ref'], row['h_in'], row['h_l'], row['h_v']), axis=1)
        df['x_mean'] = (df['x_in'] + df['x_out']) / 2

        # LMTD and overall heat transfer coefficient
        df['LMTD'] = df.apply(lambda row: calculate_LMTD(row['Eva_Water_T_in'], row['Eva_Water_T_out'], row['Tsat']),
                              axis=1)
        df['U'] = df.apply(lambda row: calculate_U(row['Q_eva_w'], row['LMTD'], A_p, plate_params['N']), axis=1)

        # Water-side calculations
        df['mu_water_mean'] = df['t_eva_w_mean'].apply(lambda T: mu('Water', T=T, P=1))
        df['T_wall_m'] = (df['Eva_Ref_T_in'] + df['Eva_Ref_T_out'] + df['Eva_Water_T_in'] + df['Eva_Water_T_out']) / 4
        if df['T_wall_m'].isna().any():
            raise ValueError(
                "T_wall_m contains NaN values, check Eva_Water_T_in, Eva_Water_T_out, Eva_Ref_T_in, Eva_Ref_T_out")
        if not isinstance(df['T_wall_m'], pd.Series):
            df['T_wall_m'] = pd.Series(df['T_wall_m'], index=df.index)
        df['mu_wall'] = df['T_wall_m'].apply(lambda T: mu('Water', T=T, P=1))
        df['Pr_water'] = df['t_eva_w_mean'].apply(lambda T: Pr('Water', T=T, P=1))
        df['k_water'] = df['t_eva_w_mean'].apply(lambda T: k('Water', T=T, P=1))
        df['G_w'] = calculate_G(df['M_eva_w'], A_ch)
        if not isinstance(df['G_w'], pd.Series):
            df['G_w'] = pd.Series(df['G_w'], index=df.index)
        df['Re_water'] = calculate_Re(df['G_w'], D_h, df['mu_water_mean'])
        if not isinstance(df['Re_water'], pd.Series):
            df['Re_water'] = pd.Series(df['Re_water'], index=df.index)
        df['h_water'] = calculate_h_water(df['k_water'], D_h, df['Re_water'], df['Pr_water'], df['mu_water_mean'],
                                          df['mu_wall'])

        # Refrigerant-side calculations
        df['G_ch'] = calculate_G(df['m_dot_ref'] / (plate_params['N'] / 2), A_ch)
        df['rho_l'] = df['Tsat'].apply(lambda T: rho(fluid, T=T, Q=0))
        df['rho_v'] = df['Tsat'].apply(lambda T: rho(fluid, T=T, Q=1))
        df['mu_l'] = df['Tsat'].apply(lambda T: mu(fluid, T=T, Q=0))
        df['mu_v'] = df['Tsat'].apply(lambda T: mu(fluid, T=T, Q=1))
        df['k_l'] = df['Tsat'].apply(lambda T: k(fluid, T=T, Q=0))
        df['Pr_l'] = df['Tsat'].apply(lambda T: Pr(fluid, T=T, Q=0))
        df['h_fg'] = df['Eva_Ref_P_in'].apply(lambda P: h_fg(fluid, P))
        df['Xtt'] = df.apply(
            lambda row: calculate_Xtt(row['x_mean'], row['rho_l'], row['rho_v'], row['mu_l'], row['mu_v']), axis=1)
        df['Bo'] = df.apply(lambda row: calculate_Bo(row['HeatFlux'], row['G_ch'], row['h_fg']), axis=1)
        df['BoXtt'] = df['Bo'] * df['Xtt']
        df['BoilingRegime'] = calculate_boiling_regime(df['BoXtt'])

        # Additional refrigerant calculations
        df['v_l'] = df['Tsat'].apply(lambda T: calculate_specific_volumes(fluid, T, Q=0))
        df['v_v'] = df['Tsat'].apply(lambda T: calculate_specific_volumes(fluid, T, Q=1))
        df['v_fg'] = df['v_v'] - df['v_l']
        df['v_m'] = df['x_mean'] * df['v_v'] + (1 - df['x_mean']) * df['v_l']
        df['u_m'] = df['G_ch'] * df['v_m']
        df['rho_m'] = 1 / ((df['x_mean'] / df['rho_v']) + ((1 - df['x_mean']) / df['rho_l']))
        df['G_eq'] = df['G_ch'] * ((1 - df['x_mean']) + df['x_mean'] * ((df['rho_l'] / df['rho_v']) ** 0.5))
        df['Re_ref_lo'] = calculate_Re(df['G_ch'], D_h, df['mu_l'])
        df['Re_ref_eq'] = calculate_Re(df['G_eq'], D_h, df['mu_l'])
        df['Bo_ref_lo'] = df['HeatFlux'] / (df['G_eq'] * df['h_fg'])

        # Pressure drop calculations
        df[['DeltaPg', 'DeltaPa', 'DeltaPp', 'DeltaPf', 'f', 'rho_m']] = df.apply(
            lambda row: calculate_pressure_drops(
                row['G_ch'], row['x_in'], row['x_out'], row['rho_l'], row['rho_v'],
                row['v_fg'], row['v_m'], row['u_m'], D_h, L_p, row['Eva_Ref_P_in'], row['Eva_Ref_P_out']
            ), axis=1, result_type='expand'
        )

        # Refrigerant heat transfer coefficient
        df['h_ref'] = df.apply(lambda row: calculate_h_ref(row['U'], row['h_water'], t_plate_mm, k_plate), axis=1)
        df['Nu_ref'] = df['h_ref'] * D_h / df['k_l']

        # Create output DataFrame with selected columns
        output_df = pd.DataFrame({
            'Saturated Temperature': df['Tsat'],
            'Hot Water Heat Transfer Rate': df['Q_eva_w'],
            'Cold Water Heat Transfer Rate': df['Q_cond_w'],
            'Energy Balance': df['Energy_blance'],
            'Ref Mass Flux': df['G_ch'],
            'Ref Reynold number': calculate_Re(df['G_ch'], D_h, df['mu_l']),
            'Ref Prandl number': df['Pr_l'],
            'Overall heat transfer coefficient': df['U'],
            'Heat transfer coefficient of Refrigerant': df['h_ref'],
            'Heat transfer coefficient of Water': df['h_water'],
            'Ref Enthalpy inlet': df['h_in'],
            'Ref Enthalpy outlet': df['h_in'] + (df['Q_eva_w'] * 1000 / df['m_dot_ref']),
            'Friction Pressure Drop': df['DeltaPf'],
            'Friction Factor': df['f'],
            'Water Reynold number': df['Re_water'],
            'Water Prandl number': df['Pr_water'],
            'Heat Flux': df['HeatFlux'],
            'LMTD': df['LMTD'],
            'x_in': df['x_in'],
            'x_out': df['x_out'],
            'Mean Vapor Quality': df['x_mean'],
            'Bo': df['Bo'],
            'Xtt': df['Xtt'],
            'Bo*Xtt': df['BoXtt'],
            'Boiling': df['BoilingRegime'],
            'G_eq': df['G_eq'],
            'Re_ref_lo': df['Re_ref_lo'],
            'Re_ref_eq': df['Re_ref_eq'],
            'Pr_ref_lo': df['Pr_l'],
            'Bo_ref_lo': df['Bo_ref_lo'],
            'Nu_ref': df['Nu_ref']
        })

        return df

    except Exception as e:
        print(f"Error processing DataFrame: {str(e)}")
        return None
"""

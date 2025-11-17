import pandas as pd
import numpy as np
import Eva_utils
import datetime
import os
import xlsxwriter
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import statsmodels.api as sm
import seaborn as sns

# === A. Load and prepare data ===
EXCEL_PATH = 'G:/Other computers/My Computer/JBNU/Project/PLATE HEAT EXCHANGER/DATA/0.Data/Raw/Eva/Eva134a/Eva_R134a.xlsx'
COLUMN_NAMES = [
    "Condition", "Ref_mass_flow_kgph", "Eva_Ref_T_in", "Eva_Ref_T_out", "Eva_Water_T_in", "Eva_Water_T_out",
    "Eva_Ref_P_in", "Eva_Ref_P_out", "Eva_Water_DP", "Cond_Ref_T_in", "Cond_Ref_T_out", "Cond_Water_T_in",
    "Cond_Water_T_out", "Cond_Ref_P_in", "Cond_Ref_P_out", "Cond_Water_DP", "Preheater_T_in", "Pump_P_out",
    "Hot_Water_LPM", "Chilled_Water_LPM", "Q_pre_kW"
]

# Load Excel and clean
df_raw = pd.read_excel(EXCEL_PATH, sheet_name='Sheet1', skiprows=range(5))
df_raw.columns = COLUMN_NAMES
df = df_raw.copy()

# === B. Device geometry ===
plate_params = {
    'W': 111e-3,
    'L': 526e-3,
    'D_p': 23e-3,
    'lambda': 8e-3,
    'b': 1.15e-3,
    'k': 16.2,
    's': 2.3e-3,
    't': 0.3e-3,
    'N': 22
}

A_p, A_e, A_ch, D_h, gamma_plate, L_p, N_cp = Eva_utils.calc_geometry(plate_params)

# === C. Compute thermo-physical properties and performance ===

df['Eva_Ref_T_sat_Pump'] = df['Pump_P_out'].apply(lambda P: Eva_utils.calculate_Ts(P, 'R134a'))

df['Eva_Ref_enthalpy_fg_Pump'] = df['Preheater_T_in'].apply(lambda T: Eva_utils.calculate_enthalpy_phase_change(T, 'R134a'))

df['Eva_Ref_Cp_Pump'] = df.apply(lambda row: Eva_utils.calculate_cp_Ref(
    row['Preheater_T_in'],
    row['Pump_P_out'],
    'R134a'), axis=1)

df['x_in'] = df.apply(lambda row: Eva_utils.calculate_x_in(
    row['Q_pre_kW'],
    row['Ref_mass_flow_kgph'],
    row['Eva_Ref_Cp_Pump'],
    row['Eva_Ref_T_sat_Pump'],
    row['Eva_Ref_T_in'],
    row['Eva_Ref_enthalpy_fg_Pump'],), axis=1)

df['Eva_Ref_T_sat'] = df.apply(lambda row: Eva_utils.calculate_Tsat(row['Eva_Ref_P_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Water_t_mean'] = (df['Eva_Water_T_in'] + df['Eva_Water_T_out']) / 2

df['Eva_Water_Cp'] = df['Eva_Water_t_mean'].apply(lambda T: Eva_utils.calculate_cp_water(T))

df['Eva_Water_Density'] = df['Eva_Water_t_mean'].apply(lambda T: Eva_utils.calculate_density_water(T))

df['Eva_Water_Viscosity'] = df['Eva_Water_t_mean'].apply(lambda T: Eva_utils.calculate_viscosity_water(T))

df['Eva_Water_ThermalConductivity'] = df['Eva_Water_t_mean'].apply(lambda T: Eva_utils.calculate_thermal_conductivity_water(T))

df['Eva_Water_Pr'] = df['Eva_Water_t_mean'].apply(lambda T: Eva_utils.calculate_prandtl_water(T))

df['Cond_Water_t_mean'] = (df['Cond_Water_T_in'] + df['Cond_Water_T_out']) / 2

df['Cond_Water_Cp'] = df['Cond_Water_t_mean'].apply(lambda T: Eva_utils.calculate_cp_water(T))

df['Cond_Water_Density'] = df['Cond_Water_t_mean'].apply(lambda T: Eva_utils.calculate_density_water(T))

df['Cond_Water_Viscosity'] = df['Cond_Water_t_mean'].apply(lambda T: Eva_utils.calculate_viscosity_water(T))

df['Cond_Water_ThermalConductivity'] = df['Cond_Water_t_mean'].apply(lambda T: Eva_utils.calculate_thermal_conductivity_water(T))

df['Cond_Water_Pr'] = df['Cond_Water_t_mean'].apply(lambda T: Eva_utils.calculate_prandtl_water(T))

df['Wall_Temperature'] = (df['Eva_Water_T_in'] + df['Eva_Water_T_out'] + df['Eva_Ref_T_in'] + df['Eva_Ref_T_out']) / 4

df['Wall_Viscosity'] = df['Wall_Temperature'].apply(lambda T: Eva_utils.calculate_viscosity_water(T))

df['Eva_Ref_t_mean'] = (df['Eva_Ref_T_in'] + df['Eva_Ref_T_out']) / 2

df['Eva_Ref_enthalpy_fg_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_enthalpy_phase_change(T, 'R134a'))

df['Eva_Ref_rho_f_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_rho_l_Ref(T, 'R134a'))

df['Eva_Ref_rho_g_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_rho_v_Ref(T, 'R134a'))

df['Eva_Ref_mu_f_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_mu_l_Ref(T, 'R134a'))

df['Eva_Ref_mu_g_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_mu_v_Ref(T, 'R134a'))

df['Eva_Ref_Pr_lo_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_prandtl_Ref_liq(T, 'R134a'))

df['Eva_Ref_k_lo_mean'] = df['Eva_Ref_t_mean'].apply(lambda T: Eva_utils.calculate_thermal_conductivity_Ref(T, 'R134a'))

df['Eva_Ref_Viscosity_inlet'] = df.apply(lambda row: Eva_utils.calculate_viscosity_xin_Ref(row['Eva_Ref_T_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Ref_Cp_inlet'] = df.apply(lambda row: Eva_utils.calculate_cp_xin_Ref(row['Eva_Ref_T_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Ref_k_inlet'] = df.apply(lambda row: Eva_utils.calculate_thermal_conductivity_xin_Ref(row['Eva_Ref_T_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Ref_Pr_in'] = df.apply(lambda row: Eva_utils.calculate_prandtl_xin_Ref(row['Eva_Ref_T_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Ref_enthalpy_in'] = df.apply(lambda row: Eva_utils.calculate_enthalpy_Ref_inlet(row['Eva_Ref_T_in'], row['x_in'], 'R134a'), axis=1)

df['Eva_Ref_v_v_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_specific_volume_gas(T, 'R134a'))

df['Eva_Ref_v_f_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_specific_volume_liq(T, 'R134a'))

df['Eva_Ref_v_fg_sat'] = df['Eva_Ref_v_v_sat'] - df['Eva_Ref_v_f_sat']

df['Eva_Ref_rho_v_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_rho_v_Ref(T, 'R134a'))

df['Eva_Ref_rho_f_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_rho_l_Ref(T, 'R134a'))

df['Eva_Ref_enthalpy_v_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_enthalpy_Ref_gas(T, 'R134a'))

df['Eva_Ref_enthalpy_f_sat'] = df['Eva_Ref_T_sat'].apply(lambda T: Eva_utils.calculate_enthalpy_Ref_liquid(T, 'R134a'))




df['Eva_Water_MassFlowRate'] = (df['Hot_Water_LPM'] / 60 ) * (df['Eva_Water_Density'] / 1000)

df['Eva_Water_HeatTransferRate'] = df['Eva_Water_MassFlowRate'] * df['Eva_Water_Cp'] * (df['Eva_Water_T_in'] - df['Eva_Water_T_out'])

df['Cond_Water_MassFlowRate'] = (df['Chilled_Water_LPM'] / 60 ) * (df['Cond_Water_Density'] / 1000)

df['Cond_Water_HeatTransferRate'] = df['Cond_Water_MassFlowRate'] * df['Cond_Water_Cp'] * (df['Cond_Water_T_out'] - df['Cond_Water_T_in'])

df['HeatBalance'] = abs(df['Cond_Water_HeatTransferRate'] - df['Eva_Water_HeatTransferRate']) / df['Eva_Water_HeatTransferRate']


df['Eva_Ref_enthalpy_out'] = (df['Eva_Water_HeatTransferRate'] / (df['Ref_mass_flow_kgph'] / 3600)) + df['Eva_Ref_enthalpy_in']

df['Eva_Ref_x_out'] = (df['Eva_Ref_enthalpy_out'] - df['Eva_Ref_enthalpy_f_sat']) / (df['Eva_Ref_enthalpy_v_sat'] - df['Eva_Ref_enthalpy_f_sat'])

df['Eva_Ref_x_mean'] = (df['x_in'] + df['Eva_Ref_x_out']) / 2

df['Eva_Ref_DeltaX'] = abs(df['x_in'] - df['Eva_Ref_x_out'])

df['Eva_Ref_rho_mean_sat'] = pow(((df['Eva_Ref_x_mean'] / df['Eva_Ref_rho_v_sat']) + ((1 - df['Eva_Ref_x_mean']) / df['Eva_Ref_rho_f_sat'])), -1)

df['Eva_HeatFlux'] = df['Eva_Water_HeatTransferRate'] / A_e

df['Eva_Ref_m_dot_ch'] = (df['Ref_mass_flow_kgph'] / 3600) / N_cp

df['Eva_Ref_G_dot'] = df['Eva_Ref_m_dot_ch'] / A_ch

df['Eva_Ref_Re'] = (df['Eva_Ref_G_dot'] * D_h) / df['Eva_Ref_Viscosity_inlet']

df['Eva_Ref_LMTD'] = df.apply(lambda row: Eva_utils.calculate_LMTD(
    row['Eva_Water_T_in'],
    row['Eva_Water_T_out'],
    row['Eva_Ref_T_sat']), axis=1)

df['Eva_Ref_U'] = (df['Eva_Water_HeatTransferRate']) / (df['Eva_Ref_LMTD'] * A_p * (plate_params['N'] - 2))

df['Eva_Water_m_dot'] = ((df['Hot_Water_LPM'] / 60 ) * (df['Eva_Water_Density'] / 1000)) / N_cp

df['Eva_Water_G_dot'] = df['Eva_Water_m_dot'] / A_ch

df['Eva_Water_Re'] = df['Eva_Water_G_dot'] * D_h / df['Eva_Water_Viscosity']

df['Eva_Water_h'] = 0.671 * (df['Eva_Water_ThermalConductivity'] / D_h) * pow(df['Eva_Water_Re'], 0.541) * pow(df['Eva_Water_Pr'], (1/3))

df['Eva_R_BPHE'] = plate_params['t'] / plate_params['k']

df['Eva_Ref_h'] = 1 / ((1 / (df['Eva_Ref_U'] * 1000)) - (1 / (df['Eva_Water_h'] * 1000)) - df['Eva_R_BPHE'])

df['Eva_Ref_Nu'] = df['Eva_Ref_h'] * D_h / df['Eva_Ref_k_lo_mean']

df['Eva_Ref_v_m'] = (df['Eva_Ref_x_mean'] * df['Eva_Ref_v_v_sat']) + (1 - df['Eva_Ref_x_mean']) * df['Eva_Ref_v_f_sat']

df['Eva_Ref_u_m'] = df['Eva_Ref_v_m'] * df['Eva_Ref_G_dot']

df['Eva_Ref_DeltaPg'] = 9.81 * L_p * df['Eva_Ref_rho_mean_sat']

df['Eva_Ref_DeltaPa'] = df['Eva_Ref_v_fg_sat'] * pow(df['Eva_Ref_G_dot'], 2) * df['Eva_Ref_DeltaX']

df['Eva_Ref_DeltaPp'] = 1.5 * pow(df['Eva_Ref_u_m'], 2) / (2 * df['Eva_Ref_v_m'])

df['Eva_Ref_DeltaPt'] = (df['Eva_Ref_P_in'] - df['Eva_Ref_P_out']) * 101325

df['Eva_Ref_DeltaPf'] = df['Eva_Ref_DeltaPt'] - df['Eva_Ref_DeltaPp'] - df['Eva_Ref_DeltaPa'] - df['Eva_Ref_DeltaPg']

df['Eva_Ref_f'] = df['Eva_Ref_DeltaPf'] * (D_h / L_p) * (df['Eva_Ref_rho_mean_sat'] / (2 * pow(df['Eva_Ref_G_dot'], 2)))

df['Eva_Ref_G_dot_eq'] = df['Eva_Ref_G_dot'] * ((1 - df['Eva_Ref_x_mean']) + df['Eva_Ref_x_mean'] * pow((df['Eva_Ref_rho_f_sat'] / df['Eva_Ref_rho_v_sat']),0.5))

df['Eva_Ref_Re_lo'] = df['Eva_Ref_G_dot'] * D_h / df['Eva_Ref_mu_f_mean']

df['Eva_Ref_Re_eq'] = df['Eva_Ref_G_dot_eq'] * D_h / df['Eva_Ref_mu_f_mean']

# Tạo một DataFrame nhỏ với thông tin geometry (áp dụng cho tất cả dòng)
geometry_df = pd.DataFrame({
    'A_p': [A_p],
    'A_e': [A_e],
    'A_ch': [A_ch],
    'D_h': [D_h],
    'gamma_plate': [gamma_plate],
    'L_p': [L_p],
    'N_cp': [N_cp]
})

# === D. Lọc dữ liệu Q_pre = 0 ===
df_q0 = df[df['Q_pre_kW'] == 0].copy()

# === E. Xây dựng mô hình hồi quy ===
def heat_transfer_model(X, a, b, c):
    Re_lo, Re_eq, Pr_l = X
    return a * (Re_lo ** b) * (Re_eq ** c) * (Pr_l ** (1/3))

from sklearn.metrics import mean_absolute_percentage_error

# Vòng lặp lọc theo sai số
error_threshold = 20   # bắt đầu với sai số cho phép 20%
improvement = True
current_data = df_q0.copy()

results = []

while improvement and len(current_data) > 5:
    # X data
    X_data = np.array([
        current_data['Eva_Ref_Re_lo'],
        current_data['Eva_Ref_Re_eq'],
        current_data['Eva_Ref_Pr_lo_mean']
    ])
    y_data = current_data['Eva_Ref_h']

    # Fit mô hình
    popt, _ = curve_fit(heat_transfer_model, X_data, y_data, maxfev=10000)
    a, b, c = popt

    y_pred = heat_transfer_model(X_data, a, b, c)

    # Metrics
    r2 = r2_score(y_data, y_pred)
    mape = mean_absolute_percentage_error(y_data, y_pred) * 100
    abs_error = np.abs((y_data - y_pred) / y_data) * 100
    max_error = np.max(abs_error)

    print(f"Data size: {len(current_data)} | R²={r2:.4f} | MAPE={mape:.2f}% | Max error={max_error:.2f}%")

    if r2 >= 0.9 and mape <= 10 and max_error <= 20:
        improvement = False
    else:
        # lọc bỏ các điểm có sai số > threshold
        current_data['AbsError'] = abs_error
        current_data = current_data[current_data['AbsError'] <= error_threshold].copy()
        error_threshold -= 2

print("\n=== Hệ số hồi quy cuối cùng ===")
print(f"a = {a:.6f}, b = {b:.6f}, c = {c:.6f}")
print(f"R² = {r2:.4f}, MAPE = {mape:.2f}%, Max error = {max_error:.2f}%")

# Vẽ scatter Experimental vs Predicted h
plt.figure(figsize=(6,6))
plt.scatter(y_data, y_pred, alpha=0.6, label='Predicted vs Experimental')
plt.plot([min(y_data), max(y_data)], [min(y_data), max(y_data)], 'r--', label='Ideal')
plt.xlabel('Experimental h (W/m²·K)')
plt.ylabel('Predicted h (W/m²·K)')
plt.title(f'Correlation of h | R²={r2:.4f}, MAPE={mape:.2f}%, Max error={max_error:.2f}%')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()


# === F. Tính Nu theo công thức mới ===
current_data['Eva_Ref_h_pred'] = y_pred
current_data['Eva_Ref_Nu_pred'] = current_data['Eva_Ref_h_pred'] * D_h / current_data['Eva_Ref_k_lo_mean']

# So sánh Nu
y_Nu_exp = current_data['Eva_Ref_Nu']
y_Nu_pred = current_data['Eva_Ref_Nu_pred']

r2_nu = r2_score(y_Nu_exp, y_Nu_pred)
mape_nu = mean_absolute_percentage_error(y_Nu_exp, y_Nu_pred) * 100
max_error_nu = np.max(np.abs((y_Nu_exp - y_Nu_pred) / y_Nu_exp) * 100)

print("\n=== So sánh Nu (Exp vs Pred) ===")
print(f"Số điểm so sánh: {len(y_Nu_exp)}")
print(f"R² = {r2_nu:.4f}")
print(f"MAPE = {mape_nu:.2f}%")
print(f"Max error = {max_error_nu:.2f}%")

# Vẽ scatter Nu
plt.figure(figsize=(6,6))
plt.scatter(y_Nu_exp, y_Nu_pred, alpha=0.6, label='Nu_pred vs Nu_exp')
plt.plot([min(y_Nu_exp), max(y_Nu_exp)], [min(y_Nu_exp), max(y_Nu_exp)], 'r--', label='Ideal')
plt.xlabel('Experimental Nu')
plt.ylabel('Predicted Nu')
plt.title(f'So sánh Nu | R²={r2_nu:.4f}, MAPE={mape_nu:.2f}%, Max error={max_error_nu:.2f}%')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()


# === Hồi quy log-log cho f ===
def regression_loglog(data):
    # Chuẩn bị dữ liệu log
    X1 = np.log(data['Eva_Ref_Re_lo'].values)
    X2 = np.log(data['Eva_Ref_Re_eq'].values)
    y = np.log(data['Eva_Ref_f'].values)

    # Ma trận thiết kế
    X = np.vstack([np.ones(len(X1)), -X1, -X2]).T
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    ln_a, b, c = coeffs
    a = np.exp(ln_a)

    # Tính f dự đoán
    f_pred = a / (data['Eva_Ref_Re_lo']**b * data['Eva_Ref_Re_eq']**c)

    return a, b, c, f_pred

def evaluate(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    max_error = np.max(np.abs((y_true - y_pred) / y_true)) * 100
    return r2, mape, max_error

# === Vòng lặp ===
current_data = df.copy()   # dùng toàn bộ dữ liệu
error_threshold = 30       # sai số % ban đầu
improvement = True

while improvement and len(current_data) > 10:
    a, b, c, f_pred = regression_loglog(current_data)
    r2, mape, max_err = evaluate(current_data['Eva_Ref_f'].values, f_pred)

    print(f"R²={r2:.4f}, MAPE={mape:.2f}%, Max error={max_err:.2f}% | Data points={len(current_data)}")
    print(f"f = {a:.3e} / (Re_lo^{b:.3f} * Re_eq^{c:.3f})")

    if (r2 >= 0.9) and (mape <= 10) and (max_err <= 20):
        print("✅ Điều kiện thỏa mãn, dừng.")
        improvement = False
    else:
        # Lọc outliers theo %error > error_threshold
        errors = np.abs((current_data['Eva_Ref_f'].values - f_pred) / current_data['Eva_Ref_f'].values) * 100
        mask = errors <= error_threshold
        current_data = current_data[mask].copy()
        error_threshold -= 2  # giảm ngưỡng sai số

plt.figure(figsize=(6,6))
plt.scatter(current_data['Eva_Ref_f'], f_pred, alpha=0.7, label='Predicted vs Experimental')
min_val = min(current_data['Eva_Ref_f'].min(), f_pred.min())
max_val = max(current_data['Eva_Ref_f'].max(), f_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal (y=x)')

plt.xlabel('Experimental f')
plt.ylabel('Predicted f')
plt.title(f"So sánh f (R²={r2:.4f}, MAPE={mape:.2f}%, Max error={max_err:.2f}%)")
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()




"""
# Gom nhóm
grouped = df.groupby(['Condition'])

regression_results = []



# Chỉ giữ Q_pre = 0
df_filtered = df[df['Q_pre_kW'] == 0].copy()

# Mô hình heat transfer
def heat_transfer_model(X, a, b, c):
    Re_lo, Re_eq, Pr_l = X
    return a * (Re_lo ** b) * (Re_eq ** c) * (Pr_l ** (1/3))

# Hàm hồi quy + lọc theo sai số
def run_regression_and_filter(data, max_error_pct):
    X_data = np.array([data['Eva_Ref_Re_lo'], data['Eva_Ref_Re_eq'], data['Eva_Ref_Pr_lo_mean']])
    y_data = data['Eva_Ref_h']

    # Hồi quy
    params, _ = curve_fit(heat_transfer_model, X_data, y_data, maxfev=10000)
    a, b, c = params
    y_pred = heat_transfer_model(X_data, a, b, c)
    r2 = r2_score(y_data, y_pred)

    # Sai số tương đối (%)
    rel_error = np.abs((y_pred - y_data) / y_data) * 100

    # Lọc dữ liệu
    mask = rel_error <= max_error_pct
    filtered_data = data[mask]

    return filtered_data, a, b, c, r2, len(data), mask.sum()

# Vòng lặp lọc
error_threshold = 10
improvement = True
results = []

# Danh sách các condition được giữ lại
allowed_conditions = [
    "Tsat = 30,15LPM,[New]",
    "Tsat = 32,15LPM,[NN]",
    "Tsat = 34,15LPM,[N]",
    "Tsat = 30,11LPM,[N]",
    "Tsat = 30,19LPM",
    "Tsat = 30,15LPM,37",
    "Tsat = 30,15LPM,39",
    "Tsat = 30,15LPM,100kgh [N]",
    "Tsat = 32,15LPM,100kgh",
    "Tsat = 34,15LPM,100kgh",
    "Tsat = 30,15LPM,120kgh",
    "Tsat = 30,80kgh",
    "Tsat = 30,40kgh"
]

# Lọc dữ liệu
df_filtered = df[df['Condition'].isin(allowed_conditions)].copy()

df_regression = df_filtered.copy()

current_data = df_regression[df_filtered['Q_pre_kW'] == 0].copy()

#current_data = df.copy()


while improvement and len(current_data) > 5:
    filtered_data, a, b, c, r2, n_before, n_after = run_regression_and_filter(current_data, error_threshold)

    results.append({
        'Error threshold (%)': error_threshold,
        'Data before': n_before,
        'Data after': n_after,
        'a': a,
        'b': b,
        'c': c,
        'R2': r2
    })

    print(f"[Sai số ≤ {error_threshold}%] Data: {n_before} → {n_after} | R² = {r2:.4f}")

    if r2 >= 0.90:
        improvement = False
    else:
        error_threshold -= 2  # giảm ngưỡng sai số
        current_data = filtered_data.copy()

# Plot kết quả vòng cuối
X_data = np.array([current_data['Eva_Ref_Re_lo'], current_data['Eva_Ref_Re_eq'], current_data['Eva_Ref_Pr_lo_mean']])
y_data = current_data['Eva_Ref_h']
y_pred = heat_transfer_model(X_data, a, b, c)

# In hệ số
print(f"Hồi quy hoàn tất:")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"R² = {r2:.4f}")

plt.figure(figsize=(6, 6))
plt.scatter(y_data, y_pred, alpha=0.6, label='Predicted vs Experimental')
plt.plot([min(y_data), max(y_data)], [min(y_data), max(y_data)], 'r--', label='Ideal')
plt.xlabel('Experimental h (W/m²·K)')
plt.ylabel('Predicted h (W/m²·K)')
plt.title(f'Final Correlation (≤{error_threshold}% error) | R² = {r2:.4f}')
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()

# === 1) Tương quan h theo hệ số đã fit ===
def h_corr_from_fit(Re_lo, Re_eq, Pr_l, a, b, c, d=1/3):
    return a * (Re_lo ** b) * (Re_eq ** c) * (Pr_l ** d)

# Giả sử bạn đã có a_fit, b_fit, c_fit từ bước curve_fit trước đó
# a_fit, b_fit, c_fit = a, b, c  # nếu tên biến của bạn khác thì gán lại cho đúng

# === 2) Tính Nu dự đoán từ tương quan mới ===
# h dự đoán (W/m^2-K)
h_pred = h_corr_from_fit(
    df_filtered['Eva_Ref_Re_lo'].values,
    df_filtered['Eva_Ref_Re_eq'].values,
    df_filtered['Eva_Ref_Pr_lo_mean'].values,
    a, b, c, d=1/3
)

# Nu dự đoán = h * D_h / k_lỏng
df_filtered['Eva_Ref_Nu_corr'] = h_pred * D_h / df_filtered['Eva_Ref_k_lo_mean']

# === 3) So sánh với Nu thực nghiệm ===
# (Nu thực nghiệm đã có sẵn từ trước trong df['Eva_Ref_Nu'])
compare = df_filtered[['Eva_Ref_Nu', 'Eva_Ref_Nu_corr']].dropna().copy()

# Các chỉ số đánh giá
y_true = compare['Eva_Ref_Nu'].values
y_pred = compare['Eva_Ref_Nu_corr'].values

R2   = r2_score(y_true, y_pred)
MAE  = mean_absolute_error(y_true, y_pred)
MAPE = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print("=== So sánh Nu thực nghiệm vs Nu từ tương quan mới ===")
print(f"Số điểm so sánh: {len(compare)}")
print(f"R²  = {R2:.4f}")
print(f"MAE = {MAE:.3f}")
print(f"MAPE= {MAPE:.2f} %")

# (tuỳ chọn) Vẽ biểu đồ parity
import matplotlib.pyplot as plt

plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.6, label='Dữ liệu')
minv, maxv = np.nanmin(y_true), np.nanmax(y_true)
plt.plot([minv, maxv], [minv, maxv], 'r--', label='Đường y = ŷ')
plt.xlabel('Nu thực nghiệm')
plt.ylabel('Nu dự đoán (tương quan)')
plt.title('So sánh Nu (thực nghiệm vs tương quan)')
plt.grid(True)
plt.legend()
plt.axis('equal')
plt.tight_layout()
plt.show()

"""

"""
X = df[['Eva_Ref_Re_lo', 'Eva_Ref_Re_eq', 'Eva_Ref_Pr_lo_mean']].values.T
Re_lo, Re_eq, Pr_l = X
y = df['Eva_Ref_h'].values

# Định nghĩa mô hình hồi quy
def heat_transfer_model(X, a, b, c):
    Re_lo, Re_eq, Pr_l = X
    return a * (Re_lo ** b) * (Re_eq ** c) * (Pr_l ** (1/3))

# Thực hiện hồi quy
params, _ = curve_fit(heat_transfer_model, X, y, maxfev=10000)
a, b, c = params

# Dự đoán
y_pred = heat_transfer_model(X, a, b, c)
r2 = r2_score(y, y_pred)

# In hệ số
print(f"Hồi quy hoàn tất:")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"R² = {r2:.4f}")

# Vẽ biểu đồ
plt.figure(figsize=(6,6))
plt.scatter(y, y_pred, c='blue', alpha=0.6, label='Predicted vs Experimental')
plt.plot([min(y), max(y)], [min(y), max(y)], 'r--', label='Ideal (y = ŷ)')
plt.xlabel('Experimental h (kW/m²·K)')
plt.ylabel('Predicted h (kW/m²·K)')
plt.title('Correlation of Heat Transfer Coefficient')
plt.grid(True)
plt.legend()
plt.axis('equal')
plt.tight_layout()
plt.show()
"""


# Lấy thời gian hiện tại và định dạng tên file
now = datetime.datetime.now()
timestamp = now.strftime("%Y%m%d_%H%M%S")  # định dạng: 20250729_235959

# Tên file đầu ra có thời gian
file_name = f"Eva_R134a_result_{timestamp}.xlsx"

# Đường dẫn thư mục lưu
output_dir = "G:/Other computers/My Computer/JBNU/Project/PLATE HEAT EXCHANGER/DATA/0.Data/Raw/Eva"
output_path = os.path.join(output_dir, file_name)

# Xuất DataFrame ra Excel
#df.to_excel(output_path, index=False)

# === E. Xuất ra file Excel với cả geometry và df ===
with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
    # Ghi geometry trước (từ dòng 0)
    geometry_df.to_excel(writer, sheet_name='Sheet1', index=False, startrow=0)

    # Ghi df từ dòng tiếp theo (cách ra 2 dòng)
    df.to_excel(writer, sheet_name='Sheet1', index=False, startrow=geometry_df.shape[0] + 2)


print(f"✅ File đã được xuất thành công tại: {output_path}")

# === D. Save results ===
#results_df.to_excel("Output_Eva134a_Results.xlsx", index=False)
#print("✅ Đã lưu kết quả vào Output_Eva134a_Results.xlsx")

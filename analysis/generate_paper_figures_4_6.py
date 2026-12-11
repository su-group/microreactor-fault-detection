"""
Generate Figure 4, 5, 6 for the main manuscript:
- Figure 4: DS0 (normal operation) process monitoring
- Figure 5: DS1 (pump fault) process monitoring
- Figure 6: DS2 (heating fault) process monitoring
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 色盲友好配色方案1
normal_color = '#1f77b4'  # 蓝色
fault_color = '#ff7f0e'   # 橙色
onset_color = '#7f7f7f'   # 灰色

variables = [
    ('process_temp1', 'Process Temp. 1 (°C)'),
    ('process_temp2', 'Process Temp. 2 (°C)'),
    ('process_temp3', 'Process Temp. 3 (°C)'),
    ('pump2_pressure', 'Pump-2 Pressure (bar)'),
    ('pump3_flow_rate', 'Pump-3 Flow Rate (mL/min)'),
    ('bath_temp', 'Water-bath Temp. (°C)')
]

# ========== DS0: 正常数据（只有蓝色） ==========
print("Generating DS0...")
df0 = pd.read_csv('D:/桌面/项目总合/microreactor-fault-detection_release/data/normal/DS0.csv')
time0 = np.arange(len(df0))

fig0, axes0 = plt.subplots(3, 2, figsize=(12, 10))
fig0.subplots_adjust(hspace=0.35, wspace=0.25, left=0.08, right=0.97, top=0.97, bottom=0.05)

for idx, (ax, (var, label)) in enumerate(zip(axes0.flat, variables)):
    ax.plot(time0, df0[var], color=normal_color, linewidth=1.0, alpha=0.9)
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel(label, fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_xlim(0, len(df0))
    ax.text(-0.15, 1.05, chr(97+idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linewidth=0.5)

output_dir = '../results/paper_figures'
import os
os.makedirs(output_dir, exist_ok=True)
plt.savefig(f'{output_dir}/Figure_4_DS0_process_monitoring.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/Figure_4_DS0_process_monitoring.pdf', bbox_inches='tight')
print(f"DS0 saved (data points: {len(df0)})")
plt.close()


# ========== DS1: 泵3骤停故障 ==========
print("Generating DS1...")
df1 = pd.read_csv('D:/桌面/项目总合/microreactor-fault-detection_release/data/fault/DS1.csv')
time1 = np.arange(len(df1))
fault_onset1 = df1[df1['fault_phase'] == 1].index[0]

fig1, axes1 = plt.subplots(3, 2, figsize=(12, 10))
fig1.subplots_adjust(hspace=0.35, wspace=0.25, left=0.08, right=0.97, top=0.97, bottom=0.08)

for idx, (ax, (var, label)) in enumerate(zip(axes1.flat, variables)):
    ax.plot(time1[:fault_onset1], df1[var][:fault_onset1],
            color=normal_color, linewidth=1.0, alpha=0.9,
            label='Normal segment' if idx == 0 else '')
    ax.plot(time1[fault_onset1:], df1[var][fault_onset1:],
            color=fault_color, linewidth=1.0, alpha=0.9,
            label='Fault segment' if idx == 0 else '')
    ax.axvline(x=fault_onset1, color=onset_color,
               linestyle='--', linewidth=1.5, alpha=0.7,
               label='Fault onset' if idx == 0 else '')
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel(label, fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_xlim(0, len(df1))
    ax.text(-0.15, 1.05, chr(97+idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linewidth=0.5)

handles, labels = axes1.flat[0].get_legend_handles_labels()
fig1.legend(handles, labels, loc='lower center', ncol=3,
           frameon=True, fontsize=11, bbox_to_anchor=(0.5, 0.01))

plt.savefig(f'{output_dir}/Figure_5_DS1_process_monitoring.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/Figure_5_DS1_process_monitoring.pdf', bbox_inches='tight')
print(f"DS1 saved (data points: {len(df1)}, fault onset: {fault_onset1})")
plt.close()


# ========== DS2: 水浴加热故障 ==========
print("Generating DS2...")
df2 = pd.read_csv('D:/桌面/项目总合/microreactor-fault-detection_release/data/fault/DS2.csv')
time2 = np.arange(len(df2))
fault_onset2 = df2[df2['fault_phase'] == 1].index[0]

fig2, axes2 = plt.subplots(3, 2, figsize=(12, 10))
fig2.subplots_adjust(hspace=0.35, wspace=0.25, left=0.08, right=0.97, top=0.97, bottom=0.08)

for idx, (ax, (var, label)) in enumerate(zip(axes2.flat, variables)):
    ax.plot(time2[:fault_onset2], df2[var][:fault_onset2],
            color=normal_color, linewidth=1.0, alpha=0.9,
            label='Normal segment' if idx == 0 else '')
    ax.plot(time2[fault_onset2:], df2[var][fault_onset2:],
            color=fault_color, linewidth=1.0, alpha=0.9,
            label='Fault segment' if idx == 0 else '')
    ax.axvline(x=fault_onset2, color=onset_color,
               linestyle='--', linewidth=1.5, alpha=0.7,
               label='Fault onset' if idx == 0 else '')
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_ylabel(label, fontsize=11)
    ax.tick_params(labelsize=10)
    ax.set_xlim(0, len(df2))
    ax.text(-0.15, 1.05, chr(97+idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linewidth=0.5)

handles, labels = axes2.flat[0].get_legend_handles_labels()
fig2.legend(handles, labels, loc='lower center', ncol=3,
           frameon=True, fontsize=11, bbox_to_anchor=(0.5, 0.01))

plt.savefig(f'{output_dir}/Figure_6_DS2_process_monitoring.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/Figure_6_DS2_process_monitoring.pdf', bbox_inches='tight')
print(f"DS2 saved (data points: {len(df2)}, fault onset: {fault_onset2})")
plt.close()

print("\n" + "="*70)
print("All manuscript figures (4-6) generated successfully!")
print("Color scheme: Blue-Orange (colorblind-friendly)")
print(f"Location: {output_dir}/")
print("Files: Figure_4_DS0, Figure_5_DS1, Figure_6_DS2 (.png and .pdf)")
print("="*70)

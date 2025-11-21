import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. CẤU HÌNH ---

# Thiết lập để Matplotlib sử dụng font chữ tương tự LaTeX và render toán học
plt.rcParams.update({
    "text.usetex": False, # <<<<<< THAY ĐỔI QUAN TRỌNG: Tắt việc sử dụng LaTeX ngoài
    "font.family": "serif",
    "mathtext.fontset": "cm", # Sử dụng font Computer Modern cho toán học (giống LaTeX)
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.figsize": (8, 5) 
})


FIGURE_DIR = "./figures/"
os.makedirs(FIGURE_DIR, exist_ok=True)
OUTPUT_FILENAME = os.path.join(FIGURE_DIR, "skr_vs_eta.pdf")

# --- 2. ĐỊNH NGHĨA CÁC HÀM TOÁN HỌC MÔ PHỎNG ---

# Hàm mô phỏng SKR cho hành động Low-Power / High-Rate (a_L)
def skr_low_power(eta, peak_skr=1.0, cutoff=0.35, sharpness=50):
    """
    Hàm này có SKR đỉnh cao, nhưng bị cắt đột ngột ở một ngưỡng eta tương đối cao.
    Sử dụng hàm sigmoid ngược để tạo ra sự sụt giảm nhanh.
    """
    # Chỉ tính toán cho các giá trị eta > cutoff
    valid_eta = eta[eta > cutoff]
    skr = peak_skr * (1 / (1 + np.exp(-sharpness * (valid_eta - (cutoff + 0.05)))))

    # Tạo mảng kết quả với kích thước ban đầu của eta
    result = np.zeros_like(eta)
    result[eta > cutoff] = skr
    return result

# Hàm mô phỏng SKR cho hành động High-Power / High-Robustness (a_H)
def skr_high_power(eta, peak_skr=0.6, cutoff=0.25, sharpness=40):
    """
    Hàm này có SKR đỉnh thấp hơn, nhưng tồn tại được ở eta thấp hơn.
    """
    valid_eta = eta[eta > cutoff]
    skr = peak_skr * (1 / (1 + np.exp(-sharpness * (valid_eta - (cutoff + 0.08)))))

    result = np.zeros_like(eta)
    result[eta > cutoff] = skr
    return result

# --- 3. TÍNH TOÁN VÀ TÌM CÁC ĐIỂM ĐẶC BIỆT ---

# Tạo dải giá trị cho trục eta
eta_values = np.linspace(0, 1.0, 500)

# Tính giá trị SKR cho mỗi hành động
skr_l = skr_low_power(eta_values)
skr_h = skr_high_power(eta_values)

# Tìm giao điểm (threshold)
# Tìm chỉ số nơi skr_l bắt đầu nhỏ hơn skr_h (sau khi cả hai đều lớn hơn 0)
idx = np.where((skr_l < skr_h) & (skr_l > 0))[0]
if len(idx) > 0:
    intersection_idx = idx[0]
    eta_threshold = eta_values[intersection_idx]
    skr_threshold = skr_h[intersection_idx]
else:
    # Trường hợp dự phòng nếu không tìm thấy giao điểm
    intersection_idx = 250
    eta_threshold = 0.5
    skr_threshold = 0.5

# Xác định các điểm cutoff
eta_cutoff_l = 0.35
eta_cutoff_h = 0.25


# --- 4. VẼ ĐỒ THỊ ---

fig, ax = plt.subplots()

# Vẽ hai đường cong SKR
ax.plot(eta_values, skr_l, color='royalblue', linewidth=2.5, label=r'$SKR(a_L, \eta)$ (High-Rate)')
ax.plot(eta_values, skr_h, color='firebrick', linewidth=2.5, label=r'$SKR(a_H, \eta)$ (High-Power)')

# Đánh dấu các điểm đặc biệt
# Giao điểm
ax.plot(eta_threshold, skr_threshold, 'ko', markersize=8) # 'ko' là điểm tròn màu đen
ax.axvline(x=eta_threshold, color='gray', linestyle='--', linewidth=1)
ax.text(eta_threshold, -0.1, r'$\eta_{\mathrm{threshold}}$', ha='center', fontsize=14, color='black')

# Cutoff lines
ax.axvline(x=eta_cutoff_l, color='royalblue', linestyle=':', linewidth=1)
ax.text(eta_cutoff_l, -0.05, r'$\eta_{\mathrm{cutoff}, L}$', ha='center', fontsize=12, color='royalblue')

ax.axvline(x=eta_cutoff_h, color='firebrick', linestyle=':', linewidth=1)
ax.text(eta_cutoff_h, -0.05, r'$\eta_{\mathrm{cutoff}, H}$', ha='center', fontsize=12, color='firebrick')

# Thêm nhãn cho các vùng tối ưu
ax.text( (eta_threshold + 1.0) / 2, 0.4, r'Optimal: $\pi^*(\eta) = a_L$', ha='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
ax.text( (eta_cutoff_h + eta_threshold) / 2, 0.1, r'Optimal: $\pi^*(\eta) = a_H$', ha='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))

# Cấu hình đồ thị (nhãn, giới hạn, v.v.)
ax.set_xlabel(r'Channel Transmittance ($\eta$)')
ax.set_ylabel(r'Secret Key Rate (SKR) [arbitrary units]')
ax.set_title(r'Conceptual Model of SKR vs. Transmittance', fontsize=16)

ax.set_xlim(0, 1)
ax.set_ylim(bottom=-0.15) # Để có không gian cho các nhãn ở dưới

ax.grid(True, which='both', linestyle=':', linewidth=0.5)
ax.legend(loc='upper left')

# Tinh chỉnh layout và lưu file
plt.tight_layout()
plt.savefig(OUTPUT_FILENAME)

print(f"Đã lưu hình ảnh thành công tại: {OUTPUT_FILENAME}")

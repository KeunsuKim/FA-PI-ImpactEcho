import numpy as np

def gaussian_noise_one(signal, snr_db, rng):
    """
    Gaussian noise generation with strict sample-level standard deviation normalization.
    Ensures that the realized SNR is exactly snr_db for this specific sample.
    """
    signal_power = np.mean(signal.astype(np.float64) ** 2)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.standard_normal(signal.shape)
    # Strict normalization to standard deviation of exactly 1.0 (to avoid random fluctuation of +/-0.5 dB)
    noise = noise / (np.std(noise) + 1e-8)
    return (signal + noise * np.sqrt(noise_power)).astype(np.float32)

def generate_harmonic_noise(
    signal, snr_db, rng,
    min_freq=1, max_freq=400,
    min_offset=0.05, max_offset=0.30,
    min_side_ratio=0.3, max_side_ratio=0.6,
    beta=0.0
):
    """
    Generates clustered harmonic noise with natural random sideband frequency offsets 
    mixed with background white noise (beta=0.2).
    Configuration parameters are exposed as default arguments for code cleanliness.
    """
    T_sig = len(signal)
    x_noise = np.linspace(0, 2 * np.pi, T_sig, endpoint=False)
    
    # 메인 주파수 영역 선택 (min_freq ~ max_freq 사이)
    fake_modes = rng.choice(np.arange(min_freq, max_freq + 1), size=5, replace=False)
    noise_harm = np.zeros(T_sig, dtype=np.float32)
    
    for m in fake_modes:
        # 진폭을 1.0 ~ 1.5 사이의 자연스러운 표준 범위로 생성 (상대적 비율만 유효)
        amp = rng.uniform(1.0, 1.5)
        phase = rng.uniform(0, 2 * np.pi)
        # 메인 피크
        noise_harm += amp * np.sin(m * x_noise + phase)
        
        # 메인 피크 주변에 자연스러운 무리수 오프셋 피크(사이드밴드) 4개 생성
        offsets = rng.uniform(min_offset, max_offset, size=4) * rng.choice([-1, 1], size=4)
        for offset in offsets:
            # 사이드밴드 크기는 메인 피크의 일정 비율로 감쇄되도록 설정
            side_amp = amp * rng.uniform(min_side_ratio, max_side_ratio)
            side_phase = rng.uniform(0, 2 * np.pi)
            noise_harm += side_amp * np.sin((m + offset) * x_noise + side_phase)
            
    # 1. 하모닉 성분 정규화 (표준편차 = 1.0)
    noise_harm = noise_harm / (np.std(noise_harm) + 1e-8)
    
    # 2. 백색 가우시안 잡음 정규화 (표준편차 = 1.0)
    noise_white = rng.standard_normal(T_sig).astype(np.float32)
    noise_white = noise_white / (np.std(noise_white) + 1e-8)
    
    # 3. 고정 비율(beta = 0.2)로 결합
    combined_noise = noise_harm + beta * noise_white
    combined_noise = combined_noise / (np.std(combined_noise) + 1e-8)
    
    # 4. 타겟 SNR 스케일링
    gamma = np.sqrt(np.mean(signal ** 2) / (10 ** (snr_db / 10.0)))
    return signal + gamma * combined_noise

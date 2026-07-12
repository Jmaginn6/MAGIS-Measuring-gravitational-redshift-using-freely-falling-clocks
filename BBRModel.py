import numpy as np
from scipy import constants as const


class BBRModel:
    """
    BBR model for calculating phases (BBR + clock) for single clouds - comment out clock for just bbr
    """

    def __init__(self, params, steps:int |None = None):
        """
        params should contain:
        - g or GravAcc
        - InterrogationTime (T)
        """
        self.params = params

        if steps is None:
            self.steps = 1000
        else:
            self.steps = steps 
    # ------------------------------------------------------------
    # Midpoint trajectory (gravity only, first approximation)
    # ------------------------------------------------------------
    def trajectory_z(self, t, z0, v0):
        g = self.params.g 
        return z0 + v0 * t - 0.5 * g * t**2

    # ------------------------------------------------------------
    # BBR differential frequency shift Δν_BBR(T) in Hz
    # ------------------------------------------------------------
    def delta_nu_BBR(self, T):
        """
        Δν = ν2 - ν1 = -2 (T/300)^4   [Hz]
        """
        return -2.0 * (T / 300.0)**4
    
    # ------------------------------------------------------------
    # BBR- induced differential acceleration
    # ------------------------------------------------------------
    def da_BBR(self, T, dT_dz):
        # note 1/m cancels out in differential phase formula
        m87 = 87 * const.m_u
        return (8 * const.h/m87) * (T/300)**3 * dT_dz




    # ------------------------------------------------------------
    # Single cloud BBR Phase
    # ------------------------------------------------------------
    def bbr_phase_single_cloud(self, z0, v0, coeffs):

        T_int = self.params.InterrogationTime
        # t = np.linspace(0.0, 2.0 * T_int, self.steps)  # only needed for phi_clock
        # g = self.params.g  # only needed for phi_clock

        # #Midpoint trajectory - only needed for phi_clock
        # z = self.trajectory_z(t, z0, v0)
        # v = np.gradient(z, t)  # velocity - only needed for phi_clock

        # #Temperature field T(z) - only needed for phi_clock
        # Tz = np.zeros_like(z)
        # for power, a in enumerate(coeffs):
        #     Tz += a * z**power

        # #Differential BBR frequency shift - only needed for phi_clock
        # delta_nu = self.delta_nu_BBR(Tz)

        # #Clock inversion weight
        # w = np.ones_like(t)
        # w[t >= T_int] = -1.0

        # # -------------------------
        # # (A) Clock term 
     
        # # -------------------------
        # delta_m = (self.params.h_bar * self.params.w0) / (self.params.c**2)
        # U = 9.81 * z
        # # (-delta_m * self.params.c**2) +

        # integrand_clock = w *( (1/2 * delta_m * v**2) - (delta_m * U) )
        # phi_clock = (1.0 / self.params.h_bar) * np.trapz(integrand_clock, t)

        # -------------------------
        # (B) BBR term 2 - External Force (acceleration)
        # -------------------------
        z_mid = self.trajectory_z(np.array([T_int]), z0, v0)[0]

        # Midpoint temperature
        T_mid = 0.0
        for power, a in enumerate(coeffs):
            T_mid += a* z_mid**power

        # Midpoint temperature gradient
        dTdz_mid = 0.0
        for power, a in enumerate(coeffs):
            if power == 0:
                continue
            dTdz_mid += power * a * z_mid**(power - 1)

        # (1) A bar:
        a_bar = 2e-12 * (T_mid / 300.0)**3 * 100.0 * dTdz_mid  # 
        # (2) da:
        da_mdm = 7e-2 * (T_mid / 300.0) **3 * 100.0 * dTdz_mid
        # (3) Phase
        w0 = self.params.w0
        c = self.params.c
        term1 = ((2 * v0 * a_bar * T_int**2) + (a_bar**2 * T_int**3))
        term2 = (da_mdm * (v0 * T_int**2 + a_bar * T_int**3))

        phi_bbr = -(w0/c**2) * (term1 + term2)
        
        # return phi_bbr, phi_clock
        return phi_bbr, None


    # ------------------------------------------------------------
    # Differential phase (A - B)
    # ------------------------------------------------------------
    def differential_phase(self, base_params, coeffs):
        phi_A_bbr, phi_A_clock = self.bbr_phase_single_cloud(
            base_params.A_z0,
            base_params.A_v0,
            coeffs
        )
        phi_B_bbr, phi_B_clock = self.bbr_phase_single_cloud(
            base_params.B_z0,
            base_params.B_v0,
            coeffs
        )
        # return phi_A_bbr - phi_B_bbr, phi_A_bbr, phi_B_bbr, phi_A_clock, phi_B_clock
        return phi_A_bbr - phi_B_bbr, phi_A_bbr, phi_B_bbr, phi_A_clock, phi_B_clock


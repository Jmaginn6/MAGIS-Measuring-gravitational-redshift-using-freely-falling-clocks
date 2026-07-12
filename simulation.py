import numpy as np


class Simulation:
    """
    Takes n shots at a given frequency with supplied temperature data and calculates phase
    due to clock and BBR shifts in Strontium 89 clocks - two clouds A and B
    """

    def __init__(
        self,
        *,
        coeffs_array,
        bbr_model,
        base_params,
        n_shots,
        shot_frequency,
        shot_times=None,
    ):
        self.coeffs_array = coeffs_array
        self.bbr = bbr_model
        self.base_params = base_params
        self.n_shots = n_shots
        self.shot_frequency = shot_frequency
        self.shot_period = 1.0 / shot_frequency
        self.shot_times = shot_times

        self.n_shots = min(n_shots, len(coeffs_array))

    # ------------------------------------------------------------
    # Run simulation
    # ------------------------------------------------------------
    def run(self):
        """
        Run simulation over N shots.
        Returns dictionary of shot times, phases, and coefficients
        """

        # aligning times
        if self.shot_times is not None:
            shot_times = self.shot_times[:self.n_shots]
        else:
            shot_times = np.arange(self.n_shots) * self.shot_period
        
        phi_diff = np.zeros(self.n_shots)
        phi_A    = np.zeros(self.n_shots)
        phi_B    = np.zeros(self.n_shots)
        phiA_clock = np.zeros(self.n_shots)
        phiB_clock = np.zeros(self.n_shots)
        coeffs_a0 = np.zeros(self.n_shots)
        coeffs_a1 = np.zeros(self.n_shots)

        # --------------------------------------------------------
        # Shot loop
        # --------------------------------------------------------
        for i in range(self.n_shots):
            coeffs = self.coeffs_array[i]

            phi_d, phiA, phiB, phiA_clk, phiB_clk = self.bbr.differential_phase(
                self.base_params,
                coeffs
            )

            phi_diff[i] = phi_d
            phi_A[i]    = phiA
            phi_B[i]    = phiB
            phiA_clock[i] = phiA_clk
            phiB_clock[i] = phiB_clk
            coeffs_a0[i] = coeffs[0]
            coeffs_a1[i] = coeffs[1]

        return {
            "shot_times": shot_times,
            "phi_diff": phi_diff,
            "phi_A": phi_A,
            "phi_B": phi_B,
            "phiA_clock": -17.54545029929662,
            "phiB_clock": 17.773078215575094,
            "a0": coeffs_a0,
            "a1": coeffs_a1
        }

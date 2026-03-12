# mpc_controller.py
# =========================================================================================================================================================
#
#   1. MPCController — PARENT class (generic MPC, reusable for any process)
#   2. ReactorMPC    — CHILD class  (specific to our 2x2 reactor MPC)
#
#   Model Predictive Control (MPC) predicts the future behavior of the process using a model, then computes the optimal control moves to minimize
#   the difference between predicted outputs and desired set points.
#
#   At every time step it:
#     1. Predicts future outputs p steps ahead (prediction horizon)
#     2. Computes optimal control moves m steps ahead (control horizon)
#     3. Applies only the FIRST move (receding horizon principle)
#     4. Repeats at the next time step with new measurements
#
# STEP RESPONSE MODEL:
#   Instead of using the full ODE model inside the optimizer, MPC uses a simpler "step response" model: increasing by a delta each manipulated variable,
#   the responses obtained are stored in g11, g12, g21, g22 and assembled into the G matrix.
# =========================================================================================================================================================

import numpy as np


# =======================================
# PARENT CLASS — Generic MPC Controller
# =======================================

class MPCController:
    """
    Generic Model Predictive Controller (MPC) parent class.

    This handles the general MPC mathematics:
        - Building the G (step response) matrix
        - Building the R (output weight) and Q (move suppression) matrices
        - Solving the optimal control problem
        - Computing the reference trajectory

    Child classes only need to implement how to extract step response data from their specific process.

    Attributes
    ----------
    p : int
        Prediction horizon — how many steps ahead to predict.
    m : int
        Control horizon — how many future control moves to optimize.
    mv_names : list
        Names of the manipulated variables. e.g. ['FL', 'FC']
    cv_names : list
        Names of the controlled variables. e.g. ['CB', 'TL']
    n_mv : int
        Number of manipulated variables (derived from mv_names).
    n_cv : int
        Number of controlled variables (derived from cv_names).
    """

    def __init__(self, mv_names: list, cv_names: list, p: int, m: int, Q_weight: float = 0.1, R_weights: list = None):
        """
        Constructor for the generic MPC controller.

        Parameters
        ----------
        mv_names : list
            Names of the manipulated variables. e.g. ['FL', 'FC']
        cv_names : list
            Names of the controlled variables. e.g. ['CB', 'TL']
        p : int
            Prediction horizon (number of future steps to predict).
        m : int
            Control horizon (number of future moves to optimize).
            Always m <= p.
        Q_weight : float
            Move suppression weight. Higher = penalizes large control moves. Prevents the controller from making aggressive changes.
        R_weights : list, optional
            List of output weights, one per CV. Higher weight = more emphasis
            on tracking that CV. Default is equal weights of 1.0 for all CVs.
            Example for 2 CVs: [1.0, 10.0] → TL tracked 10x more than CB.

        *NOTE: p and m do not have default values configured because they are more fundamental to the controller design than the weights
        """
        self.p         = p
        self.m         = m
        self.mv_names  = mv_names                        
        self.cv_names  = cv_names                        
        self.n_mv      = len(mv_names)                   
        self.n_cv      = len(cv_names)                   
        self.Q_weight  = Q_weight                        # move suppression (lambda in some textbooks)
        self.R_weights = R_weights or [1.0] * self.n_cv  

    def build_G_matrix(self, step_responses: dict) -> np.ndarray:
        """
        Build the step response G matrix:     |g11, g12,...., g1n |
                                              |g21, ..         .  |
                                        G =   |.       .       .  |
                                              |.          .    .  |
                                              |gn1, gn2,...., gnn |

        The G matrix relates future control moves to future output changes:
            Y = G * dU + F
        where:
            Y  = future outputs (CB and TL predictions)
            dU = future control increments (dFL and dFC)
            F  = free response (what would happen with no control moves)

        G is assembled from n_cv x n_mv sub-matrices in a block structure:
            G[i,j] = response of CV i to a step in MV j
        Each sub-matrix is (p x m) and filled using the step response coefficients with a Toeplitz-like structure.

        Parameters
        ----------
        step_responses : dict
            Step response arrays indexed by (i, j) tuples where:
            i = CV index (0-based), j = MV index (0-based).
            Example for 2x2: {(0,0): g11, (0,1): g12, (1,0): g21, (1,1): g22}

        Returns
        -------
        np.ndarray, shape (n_cv * p, n_mv * m)
            The full assembled G matrix.
        """
        p    = self.p
        m    = self.m
        n_mv = self.n_mv
        n_cv = self.n_cv

        def _build_submatrix(g: np.ndarray) -> np.ndarray:
            """
            Build a (p x m) Toeplitz-like sub-matrix from step response g.

            Vectorized Python equivalent using numpy broadcasting:
                rows = min(k + j, p) - 1   for all k, j simultaneously

            Parameters
            ----------
            g : np.ndarray, shape (N,)
                1D step response vector.

            Returns
            -------
            np.ndarray, shape (p, m)
                Toeplitz-like sub-matrix.
            """
            # Create index arrays for all (row, col) combinations at once.
            # k goes from 1 to p, j goes from 0 to m-1
            k = np.arange(1, p + 1)[:, None]   # shape (p, 1) — column vector
            j = np.arange(0, m)[None, :]        # shape (1, m) — row vector

            # Broadcasting: k + j creates a (p, m) matrix of all k+j combinations
            # np.minimum clips values that exceed p (the receding horizon limit)
            row_indices = np.minimum(k + j, p) - 1   # shape (p, m), 0-based

            # Use the row indices to look up values from g
            return g[row_indices]

        # Build all sub-matrices using nested loops over CVs and MVs
        G_list = []
        for i in range(n_cv):
            G_row = []
            for j in range(n_mv):
                G_row.append(_build_submatrix(step_responses[(i, j)]))
            G_list.append(G_row)

        # Assemble the full G matrix using np.block, this way we convert it into an ndarray
        G = np.block(G_list)

        return G   # shape: (n_cv*p, n_mv*m)

    def build_weight_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the output weight matrix R and move suppression matrix Q.

        Q (move suppression, n_mv*m x n_mv*m diagonal matrix):
            - All diagonal elements = Q_weight
            - Higher Q_weight = smoother but slower control response

        R (output weights, n_cv*p x n_cv*p diagonal matrix):
            - Diagonal is split into n_cv blocks of p elements each
            - Block i has weight R_weights[i]
            - Higher weight = that CV is more important to track
            - Use higher weights to compensate for CVs with larger numerical values

        Returns
        -------
        tuple (Q_matrix, R_matrix)
            Both are diagonal numpy arrays.
        """
        p        = self.p
        m        = self.m
        n_mv     = self.n_mv
        n_cv     = self.n_cv
        R_weights = self.R_weights
        Q_weight  = self.Q_weight

        # --- Output weight matrix R (n_cv * p x n_cv * p) ---
        R_matrix = np.eye(n_cv * p)   # start with identity matrix (all 1s on diagonal)

        # Replace the 1s with the weights — one block of p elements per CV
        for i in range(n_cv):
            for k in range(p):
                R_matrix[i*p + k, i*p + k] = R_weights[i]

        # --- Move suppression matrix Q (n_mv * m x n_mv * m) ---
        Q_matrix = Q_weight * np.eye(n_mv * m)

        return Q_matrix, R_matrix

    def compute_control_law(self, G: np.ndarray) -> np.ndarray:
        """
        Compute the MPC gain matrix L = (G'RG + Q)^{-1} G'R

        This solves the least-squares optimization problem:
            minimize  (Y - W)'R(Y - W) + dU'Q dU
        subject to:  Y = G*dU + F

        The analytical solution is:
            dU* = L * (W - F)
        where L = (G'RG + Q)^{-1} G'R

        We use np.linalg.solve() instead of computing the matrix inverse explicitly --> Faster and more numerically stable.
        np.linalg.solve(A, B) solves A*X = B for X, which is equivalent to X = A^{-1} * B but without computing inv(A).

        Parameters
        ----------
        G : np.ndarray, shape (n_cv*p, n_mv*m)
            The assembled step response matrix.

        Returns
        -------
        list of np.ndarray, length n_mv
            Each element is shape (1, n_cv*p) — gain for one MV using full error vector.
        """
        # MIMO control law: L = (G'RG + Q)^{-1} G'R  shape (n_mv*m x n_cv*p)
        # Row i*m → optimal gain for d_mv[i] using full n_cv*p error vector
        Q_matrix, R_matrix = self.build_weight_matrices()
        GtR = G.T @ R_matrix
        L = np.linalg.solve(G.T @ R_matrix @ G + Q_matrix, GtR)

        return L[0:self.n_mv*self.m:self.m, :]   # shape (n_mv, n_cv*p)

    def compute_reference_trajectory(self, y_current: dict, setpoints: dict, alpha_w: dict) -> np.ndarray:
        """
        Compute the reference trajectory using a first-order filter for all CVs.

        Instead of jumping directly to the set point (which would cause aggressive control action), we define a smooth trajectory:
            w(k+1) = alpha_w * w(k) + (1 - alpha_w) * r

        alpha_w close to 1 = slow, smooth approach
        alpha_w close to 0 = fast, aggressive approach

        VECTORIZED (n_cv*p,): Computes all p future trajectory points at once using the geometric series formula instead of a for loop.

        Parameters
        ----------
        y_current : dict
            Current measured value for each CV. e.g. {'CB': 7.12, 'TL': 34.0}
        setpoints : dict
            Target setpoint for each CV. e.g. {'CB': 8.0, 'TL': 31.0}
        alpha_w : dict
            Filter coefficient per CV (0 < alpha_w < 1). e.g. {'CB': 0.97, 'TL': 0.97}

        Returns
        -------
        np.ndarray, shape (n_cv * p,)
            All reference trajectories stacked: [w_CV0, w_CV1, ..., w_CVn]
        """
        # Vectorized geometric series — the closed-form solution for k steps ahead is:
        #   w(k) = alpha_w^k * y_current + (1 - alpha_w^k) * setpoint
        k = np.arange(1, self.p + 1)   # [1, 2, 3, ..., p]

        trajectories = []
        for cv in self.cv_names:                                                  # order defined by cv_names, not by the dict
            alpha_k = alpha_w[cv] ** k                                            # [alpha^1, alpha^2, ..., alpha^p]
            w = alpha_k * y_current[cv] + (1 - alpha_k) * setpoints[cv]
            trajectories.append(w)

        return np.concatenate(trajectories)                                       # shape (n_cv * p,)


# ======================================
# CHILD CLASS — 2x2 CSTR Reactor MPC
# ======================================

class ReactorMPC(MPCController):
    """
    Model Predictive Controller specific to the 2x2 CSTR reactor problem.

    INHERITS from MPCController, which provides:
        - build_G_matrix()
        - build_weight_matrices()
        - compute_control_law()
        - compute_reference_trajectory()

    ADDS:
        - identify_step_responses() — runs perturbed simulations and extracts g vectors
        - _run_perturbation_simulations() — two perturbed simulations via model.simulate()
        - extract_step_response()   — converts simulation results into g vectors
        - compute_free_response()   — predicts future outputs with no control moves
        - select_setpoint()         — set point scheduling logic
        - update_past_moves()       — FIFO queue management
        - run()                     — main closed-loop simulation loop

    The 2x2 structure means:
        2 manipulated variables: FL (feed flow), FC (coolant flow)
        2 controlled variables:  CB (concentration B), TL (temperature)
    """

    def __init__(self, mv_names: list, cv_names: list, p: int, m: int,
                 N: dict, Q_weight: float = 0.1, R_weights: list = None, alpha_w: dict = None):
        """
        Constructor for the reactor MPC.

        Calls the parent MPCController constructor via super().__init__(),
        then adds the step response horizon lengths N and filter coefficients alpha_w.

        Parameters
        ----------
        mv_names : list
            Names of manipulated variables. e.g. ['FL', 'FC']
        cv_names : list
            Names of controlled variables. e.g. ['CB', 'TL']
        p : int
            Prediction horizon.
        m : int
            Control horizon.
        N : dict
            Number of step response coefficients per (CV, MV) pair, indexed by (i,j) tuples.
            e.g. {(0,0): 40, (0,1): 50, (1,0): 55, (1,1): 60}
            N(i,j): how far into the future the step response of CV i to MV j is modeled.
        Q_weight : float
            Move suppression weight (passed to parent).
        R_weights : list, optional
            Output weights per CV (passed to parent). e.g. [1.0, 10.0]
        alpha_w : dict, optional
            Reference trajectory filter coefficient per CV (0 < alpha_w < 1).
            e.g. {'CB': 0.97, 'TL': 0.97}. Default: 0.9 for all CVs.
        """
        # Call parent constructor to store mv_names, cv_names, p, m, Q_weight, R_weights
        super().__init__(mv_names, cv_names, p, m, Q_weight, R_weights)

        # Step response horizon lengths — one per (CV, MV) pair
        self.N = N

        # Reference trajectory filter coefficients — one per CV
        self.alpha_w = alpha_w or {cv: 0.9 for cv in cv_names}

        # Past control move queues — one FIFO queue per MV
        # Must be max(N) + p because diagonal terms shift the window by b steps
        # (p = prediction horizon)
        max_N = max(N.values())
        self.Au_past = {mv: np.zeros(max_N) for mv in mv_names}

        # MV move constraints — maximum change per step (rate limits)
        # Prevents the controller from making physically impossible moves
        # and stops numerical blow-up when the G matrix is near-singular.
        self.dMV_min = {'FL': -0.5, 'FC': -0.05}   # max decrease per step (m3/h)
        self.dMV_max = {'FL':  0.5, 'FC':  0.05}    # max increase per step (m3/h)

        # MV absolute bounds — physical limits of the valves
        self.MV_min  = {'FL':  0.0, 'FC':  0.0}    # minimum flow (m3/h)
        self.MV_max  = {'FL': 100.0, 'FC': 100.0}  # maximum flow (m3/h)


    def identify_step_responses(self, model, initial_state, initial_MVs, config) -> dict:
        """
        Identify step response coefficients by running two perturbed simulations.

        This is the entry point for step response identification — it calls _run_perturbation_simulations() to get simulation results, then 
        extract_step_response() to convert them into g vectors. N values are also clipped here if needed.

        Parameters
        ----------
        model : CSTRModel
            The reactor model instance (provides arrhenius, heat_flow, params, inlet).
        initial_state : dict
            Starting state {'CA', 'CB', 'TL', 'TC'}.
        initial_MVs : dict
            Current manipulated variables {'FL', 'FC'}.
        n_inner : int
            Number of simulation time steps for step response identification.
        dt_inner : float
            Time step for the inner simulation (h).

        Returns
        -------
        dict
            Step responses indexed by (i,j) tuples.
            {(0,0): g11, (0,1): g12, (1,0): g21, (1,1): g22}
        """
        sim_timestep = config['sim_timestep']['value']
        sr_timespan  = config['sr_timespan']['value']
        control_interval = config['control_interval']['value']
        
        # sample_every must match the control interval — if they differ, the G matrix
        # and Au_past operate on different time bases and the controller acts in reverse
        sample_every = int(control_interval / sim_timestep)   # = 10, not 16


        results_FL, results_FC = self._run_perturbation_simulations(model, initial_state, initial_MVs, sim_timestep, sr_timespan)
        
        step_responses = self.extract_step_response(results_FL, results_FC, sample_every)

        # Clip N values to actual step response array length to avoid out-of-bounds slicing
        max_len = len(next(iter(step_responses.values())))
        for key in self.N:
            if self.N[key] > max_len:
                print(f"  WARNING: N{key} clipped from {self.N[key]} to {max_len}")
                self.N[key] = max_len

        return step_responses

    def _run_perturbation_simulations(self, model, initial_state, initial_MVs, sim_timestep, sr_timespan, dFL=10.0, dFC=30.0):
    
        """
        Run two perturbed simulations using the model to obtain step response data.

        Simulation 1 — FL + δFL, FC unchanged → captures CB and TL response to FL
        Simulation 2 — FC + δFC, FL unchanged → captures CB and TL response to FC

        Parameters
        ----------
        model : CSTRModel
            The reactor model instance. Must implement simulate(initial_state, initial_MVs, config).
        initial_state : dict
            Starting state {'CA', 'CB', 'TL', 'TC'}.
        initial_MVs : dict
            Nominal manipulated variables {'FL', 'FC'}.
        n_pts : int
            Number of simulation time steps.
        dt : float
            Time step (h).
        dFL : float
            Step size for FL perturbation (default 1.0 m3/h).
        dFC : float
            Step size for FC perturbation (default 1.0 m3/h).

        Returns
        -------
        tuple (results_FL, results_FC)
            Each is a dict {'CA', 'CB', 'TL', 'TC', 'time'} of numpy arrays,
            returned directly from model.simulate().
        """
        # Build a config dict that model.simulate() expects
        # dt is in hours, but config expects seconds for sim_timestep
        config = {
            'sim_timestep': {'value': sim_timestep},
            'sim_timespan': {'value': sr_timespan}
        }
        # Simulation 1: perturb FL by +dFL, keep FC nominal
        initial_MVs_FL = {**initial_MVs, 'FL': initial_MVs['FL'] + dFL}
        results_FL = model.simulate(initial_state, initial_MVs_FL, config)

        # Simulation 2: perturb FC by +dFC, keep FL nominal
        initial_MVs_FC = {**initial_MVs, 'FC': initial_MVs['FC'] + dFC}
        results_FC = model.simulate(initial_state, initial_MVs_FC, config)

        return results_FL, results_FC


    def extract_step_response(self, results_FL: dict, results_FC: dict, sample_every: int = 10, dFL: float = 1.5, dFC: float = 2.5) -> dict:

        """
        Extract step response coefficients from two parallel simulations.

        Instead of a for loop, we use NUMPY VECTORIZED INDEXING:
            indices = [0, 16, 32, 48, ...]
            g11 = CB_perturbed[indices] - CB_perturbed[0]

        Parameters
        ----------
        results_FL : dict
            Simulation results with FL perturbed {'CA', 'CB', 'TL', 'TC'}.
        results_FC : dict
            Simulation results with FC perturbed {'CA', 'CB', 'TL', 'TC'}.
        sample_every : int
            Sample every N time steps (default 16) to build step response.

        Returns
        -------
        dict
            Step response arrays indexed by (i,j) tuples where i=CV index, j=MV index.
            Example: {(0,0): g11, (0,1): g12, (1,0): g21, (1,1): g22}
        """
        # Vectorized index extraction: [0, 16, 32, 48, ...]
        n_sr    = results_FL['CB'].size // sample_every + 1
        indices = np.arange(n_sr) * sample_every
        indices = np.clip(indices, 0, results_FL['CB'].size - 1)

        # Step responses: difference from initial value (normalised by perturbation size = 1.0)
        g11 = (results_FL['CB'][indices] - results_FL['CB'][0])/dFL  # CB response to FL step
        g12 = (results_FC['CB'][indices] - results_FC['CB'][0])/dFC   # CB response to FC step
        g21 = (results_FL['TL'][indices] - results_FL['TL'][0])/dFL   # TL response to FL step
        g22 = (results_FC['TL'][indices] - results_FC['TL'][0])/dFC   # TL response to FC step

        # Return indexed by (cv_idx, mv_idx) tuples — order guaranteed by cv_names and mv_names
        return {
            (self.cv_names.index('CB'), self.mv_names.index('FL')): g11,
            (self.cv_names.index('CB'), self.mv_names.index('FC')): g12,
            (self.cv_names.index('TL'), self.mv_names.index('FL')): g21,
            (self.cv_names.index('TL'), self.mv_names.index('FC')): g22,
        }

    def compute_free_response(self, y_current: dict, step_responses: dict) -> np.ndarray:
        """
        Compute the FREE RESPONSE — predicted future outputs assuming
        NO future control moves are made (dU = 0 from now on).

        The free response uses the history of past control moves and the step response coefficients to predict how the outputs would evolve
        on their own.

        For each CV i at prediction step b:
            f_i(b) = y_i + contributions from all past MV moves

        PARTIALLY VECTORIZED: The inner sums use numpy dot products instead of inner loops, but the outer loop over b (prediction steps) remains.

        Parameters
        ----------
        y_current : dict
            Current measured outputs. e.g. {'CB': 7.12, 'TL': 34.0}
        step_responses : dict
            Step response arrays indexed by (i,j) tuples.

        Returns
        -------
        np.ndarray, shape (n_cv * p,)
            Free response vector [f_CV0; f_CV1; ...] for all outputs stacked.
        """
        p = self.p
        f_list = []

        for i, cv in enumerate(self.cv_names):
            fi = np.zeros(p)

            for b in range(p):
                fi[b] = y_current[cv]
                for j in range(self.n_mv):
                    N_ij = self.N[(i, j)]
                    g    = step_responses[(i, j)]
                    Au   = self.Au_past[self.mv_names[j]]

                    l        = np.arange(N_ij - 1)
                    g_future = g[np.minimum(l + b + 2, N_ij - 1)]  # g(i+j)
                    g_now    = g[l + 1]                              # g(i)
                    contrib  = np.dot(g_future - g_now, Au[0:N_ij - 1])

                    fi[b] += contrib

            f_list.append(fi)

        return np.concatenate(f_list)   # shape (n_cv * p,)

    def select_setpoint(self, t: float, setpoints: dict) -> dict:
        """
        Select the active setpoints for all CVs based on current simulation time.

        Implements SET POINT SCHEDULING — different targets at different times, used to test the controller's tracking ability. 
        Each CV has its own independent time schedule with any number of setpoint changes.

        Parameters
        ----------
        t : float
            Current simulation time (h).
        setpoints : dict
            Keyed by cv_name. Each value is a dict with alternating time and value keys, numbered from 1: 'time1', 'value1', 'time2', 'value2', ...
            e.g. {'CB': {'time1': 10, 'value1': 7.12, 'time2': 30, 'value2': 8.0},
                'TL': {'time1': 10, 'value1': 34.0, 'time2': 30, 'value2': 31.0}}
            Each CV can have a different number of setpoints and different times.

        Returns
        -------
        dict
            Active setpoint for each CV at time t. e.g. {'CB': 8.0, 'TL': 31.0}
        """
        active = {}
        for cv in self.cv_names:
            sp = setpoints[cv]
            n = len([k for k in sp if k.startswith('time')])
            schedule = [(sp[f'time{i}'], sp[f'value{i}']) for i in range(1, n+1)]

            cumulative_time = 0
            active[cv] = schedule[-1][1]   # default: last value
            for duration, value in schedule:
                cumulative_time += duration
                if t < cumulative_time:
                    active[cv] = value
                    break

        return active

    def update_past_moves(self, dMV: dict):
        """
        Update the FIFO queues of past control moves for all MVs.

        FIFO = First In, First Out — oldest moves drop off the end, newest move is inserted at position 0.

        Done with numpy slicing (vectorized):
            Au_past[1:] = Au_past[:-1]   → shift everything right by 1
            Au_past[0]  = dMV            → insert new move at front

        Parameters
        ----------
        dMV : dict
            Control increments applied this step. e.g. {'FL': 0.1, 'FC': -0.05}
        """
        for mv in self.mv_names:
            self.Au_past[mv][1:] = self.Au_past[mv][:-1]   # shift right (drop oldest)
            self.Au_past[mv][0]  = dMV[mv]                 # insert newest at front

    # ---------------------
    # Main simulation loop
    # ---------------------

    def run(self, model, initial_state: dict, initial_MVs: dict, config: dict, setpoints: dict) -> dict:
        """
        Run the full closed-loop MPC simulation.

        Step responses, G matrix, and control law L are identified ONCE at the initial steady state. 

        At each MPC step:
            1. Store current measurements
            2. Compute free response F (what happens with no future moves)
            3. Advance plant by one sample time (model.step)
            4. Select active setpoints
            5. Build reference trajectory W (smooth path to setpoint)
            6. Compute optimal control moves dU = gains * (W - F)
            7. Apply rate and absolute limits to MV moves
            8. Update past move queues

        Parameters
        ----------
        model : CSTRModel
            The reactor model instance.
        initial_state : dict
            Starting state {'CA', 'CB', 'TL', 'TC'}.
        initial_MVs : dict
            Starting manipulated variables {'FL', 'FC'}.
        config : dict
            Simulation configuration with keys:
            'sim_timestep'     → inner ODE step size (seconds)
            'sim_timespan'     → total simulation duration (hours)
            'control_interval' → MPC sampling time (seconds)
        setpoints : dict
            Setpoint schedules per CV, e.g.:
            {'CB': [(10, 7.12), (30, 8.0), (55, 7.12)],
             'TL': [(10, 34.0), (30, 31.0), (55, 36.0)]}

        Returns
        -------
        dict
            Simulation results with keys: 'time', CV names, MV names,
            'TC', 'CA', and 'traj_{cv}' for each CV.
        """
        # --- Timing setup ---
        dt_outer = config['control_interval']['value'] / 3600   # seconds → hours
        n_steps  = int(config['sim_timespan']['value'] * 3600 / config['control_interval']['value'])
        reactor_config = {
            'sim_timestep': config['sim_timestep'],   # reuse from config — correct
            'sim_timespan': {'value': config['control_interval']['value'] / 3600, 'unit': 'hr'}  # 5sec → hours
        }

        # --- Initialize storage arrays ---
        time_arr = np.zeros(n_steps)
        cv_arr   = {cv: np.zeros(n_steps) for cv in self.cv_names}   # measured CV history
        mv_arr   = {mv: np.zeros(n_steps) for mv in self.mv_names}   # MV history
        traj_arr = {cv: np.zeros(n_steps) for cv in self.cv_names}   # reference trajectory history
        TC_arr   = np.zeros(n_steps)
        CA_arr   = np.zeros(n_steps)

        # --- Initialize MPC state ---
        state = initial_state.copy()   # .copy() avoids modifying the original dict
        MVs   = initial_MVs.copy()     # {'FL': 25.0, 'FC': 5.6}

        # --- Identify step responses once at the initial steady state ---
        # G matrix and control law L are fixed for the entire simulation.
        step_responses = self.identify_step_responses(model, initial_state, initial_MVs, config)
        G     = self.build_G_matrix(step_responses)
        gains = self.compute_control_law(G)   # list of n_mv gain vectors, each shape (1, n_cv*p)

        # Initial reference trajectory starts at current output (no jump at t=0)
        w_ref = {cv: state[cv] for cv in self.cv_names}

        print(f'Running MPC simulation ({n_steps} steps)...')

        # --- Main MPC loop ---
        for step in range(n_steps):

            t = (step + 1) * dt_outer
            time_arr[step] = t

            # Store current measurements
            for cv in self.cv_names:
                cv_arr[cv][step] = state[cv]
            for mv in self.mv_names:
                mv_arr[mv][step] = MVs[mv]
            TC_arr[step] = state['TC']
            CA_arr[step] = state['CA']

            # Calculate free response
            y_current = {cv: state[cv] for cv in self.cv_names}
            F = self.compute_free_response(y_current, step_responses)   # shape (n_cv*p,)

            # Advance plant by one sample time
            # state = model.step(state, MVs, dt_outer)
            sim_results = model.simulate(state,MVs,reactor_config)
            state = {key: sim_results[key][-1] for key in state}

            # Select active setpoints
            sp = self.select_setpoint(t, setpoints)

            # Build reference trajectory W
            W = self.compute_reference_trajectory(w_ref, sp, self.alpha_w)   # shape (n_cv*p,)

            # Store first trajectory value for plotting and use as next w_ref
            for i, cv in enumerate(self.cv_names):
                traj_arr[cv][step] = W[i * self.p]
            w_ref = {cv: W[i * self.p] for i, cv in enumerate(self.cv_names)}

            # Compute optimal control increments
            error = W - F   # full n_cv*p error vector
            dMV_values = gains @ error   # shape (n_mv,) — all MVs at once
            dMV = {mv: float(dMV_values[i]) for i, mv in enumerate(self.mv_names)}

            # Apply MV move constraints (rate limiting)
            for mv in self.mv_names:
                dMV[mv] = np.clip(dMV[mv], self.dMV_min[mv], self.dMV_max[mv])

            # Apply MV absolute bounds (physical valve limits)
            for mv in self.mv_names:
                MVs[mv] = np.clip(MVs[mv] + dMV[mv], self.MV_min[mv], self.MV_max[mv])

            # Update past move queues
            self.update_past_moves(dMV)

        return {
            'time': time_arr,
            **cv_arr,
            **mv_arr,
            'TC':   TC_arr,
            'CA':   CA_arr,
            **{f'traj_{cv}': traj_arr[cv] for cv in self.cv_names}
        }

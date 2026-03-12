# =============================================================================
# CSTR_simulator.py
# =============================================================================
#
#   Class 1. ODEModel  — the PARENT class (generic, reusable for any ODE system)
#   Class 2. CSTRModel — the CHILD class  (specific to our chemical reactor)
# =============================================================================

import numpy as np


# ==================================
# PARENT CLASS — Generic ODE Model
# ==================================

class ODEModel:
    """
    Generic parent class for any system described by Ordinary Differential Equations (ODEs). 

    An ODE describes derivatives:
        dCA/dt = (some function of CA, TL, FL...)

    For the derivatives calculations, the methods in this class will use the Euler method:
        CA_new = CA_old + dt * (dCA/dt)
    
    This class handles the general simulation loop. Child classes (like CSTRModel) only need to define the specific equations.

    Attributes
    ----------
    params : dict
        Dictionary of all physical constants and parameters.
    """

    def __init__(self, params):
        """
        Constructor — runs automatically when you create an instance.
        
        Example:
            model = CSTRModel(params)   # this calls __init__ automatically
        """
        # Store the parameters as an attribute so all methods can access them
        # self.params means "this object's params" — it belongs to this instance
        self.params = params

    def step(self, state, inputs):
        """
        Compute ONE simulation step — must be overridden by child class.

        If a child class forgets to implement step(), calling it will raisea clear error instead of silently doing the wrong thing.

        Parameters
        ----------
        state : dict  {'CA', 'CB', 'TL', 'TC'}
            Current values of the four state variables.
        FL : dict
            Feed volumetric flow (m3/h).
        FC : dict
            Coolant volumetric flow (m3/h).

        Returns
        -------
        dict
            New state after one time step.
        """
        # NotImplementedError forces the child class to implement this method. If you call ODEModel().step() directly, you get a clear error message.

        raise NotImplementedError("step() must be implemented by the child class (e.g. CSTRModel)")

    def simulate(self, initial_state, inputs, config):
        """
        Run the full simulation using Euler integration.

        Parameters
        ----------
        initial_state : dict 
            Starting values for all state variables. - We wanna make it generic in case we want to add other classes later with more ODEs or more variables
        inputs : dict
            All the inputs that the model might have. 
        config : dict {'sim_timestep', 'sim_timespam'}
            Configuration parameters that affect time and matrix formation

        Returns
        -------
        dict of numpy arrays, one array per initial state and input. Each array has length n_pts, storing the variable at every time step.
        """
        # Timestep and total number of points calculation
        dt = config['sim_timestep']['value']/3600                                            #dt needs to be converted to hrs
        n_pts = int(config['sim_timespan']['value']*3600/config['sim_timestep']['value'])    # n_pts needs to be an integer so that the matrices can be created



        # First we create the output arrays - more easy to compute --> Pre-allocating is faster than appending to a list at each step
        # because Python doesn't need to keep resizing memory.
        # After creating the matrix, we allocate the initial states. (First we need to calculate the number of points depending on timestep and timespan)

        results = {key: np.zeros(n_pts) for key in initial_state}

        # we need to add one more key for the time array
        results['time'] = np.linspace(0, config['sim_timespan']['value'], n_pts)  # in hours


        for key in initial_state:
            results[key][0] = initial_state[key]

        # --- Main Euler integration loop ---
        # range(1, n_pts): we start at 1 because index 0 are the initial states.
        # Each iteration computes the state at time i using the state at time i-1.
        for i in range(1, n_pts):

            # We pass i-1 values to get the initial conditions for each timestep, and then we are ready to compute the step
            current_state = {key: results[key][i-1] for key in initial_state}

            # Call the child class's step() method to compute new state.   
            # self.step() will automatically use child.step() when this is called from a child instance (example CSTRModel)
            new_state = self.step(current_state, inputs, dt)

            # Store the new state in the output arrays
            for key in initial_state:
                results[key][i] = new_state[key]

        # Return all arrays packed into a dictionary for clean access
        return results


# ============================================
# CHILD CLASS — Specific CSTR Reactor Model
# ============================================

class CSTRModel(ODEModel):
    """
    Continuous Stirred Tank Reactor (CSTR) model.

    It only ADDS or OVERRIDES:
        - step()        — the specific CSTR differential equations
        - arrhenius()   — reaction rate constant calculation
        - heat_flow()   — heat transferred from reactor to jacket

    ODEs:
        dCA/dt = (FL/V)(CA_in - CA) - K*CA
        CB     = CA_in - CA             (stoichiometry, not an ODE)
        dTL/dt = (FL/V)(TL_in - TL) - Q/(V*rho_L*Cp_L) + K*H*CA/(rho_L*Cp_L)
        dTC/dt = (FC/Vj)(TC_in - TC) + Q/(Vj*rho_C*Cp_C)
    """

    def __init__(self, params, inlet_conditions):
        """
        Constructor for the CSTR model.

        Calls the PARENT constructor first (super().__init__) to store params, then adds the inlet conditions specific to the CSTR.

        Parameters
        ----------
        params : dict
            Physical constants: alpha, R, Ea, H, U, rho_L, rho_C, Cp_L, Cp_C, S, V_tank, V_jkt
        inlet_conditions : dict
            Constant inlet values: {'CA_in', 'TL_in', 'TC_in'}
        """
        # This calls ODEModel.__init__(params) to store self.params.
        super().__init__(params)

        # Store inlet conditions — these are constant throughout the simulation (the feed composition and temperature don't change)
        self.inlet = inlet_conditions

    def arrhenius(self, TL):
        """Reaction rate constant K via Arrhenius equation."""

        alpha = self.params['alpha']
        Ea    = self.params['Ea']
        R     = self.params['R']

        return alpha * np.exp(-Ea / (R * (272.0 + TL)))

    def heat_flow(self, TL, TC):
        """
        Heat transferred equation from reactor liquid to coolant jacket:

            Q = U * S * (TL - TC)

        Parameters
        ----------
        TL : float
            Reactor liquid temperature (°C).
        TC : float
            Coolant temperature (°C).

        Returns
        -------
        float
            Heat flow Q (kJ/h). Positive = heat removed from reactor.
        """
        # Getting parameters from params dictionary
        U = self.params['U']
        S = self.params['S']

        return U * S * (TL - TC)    # negative when TL > TC (heat flows out of reactor)

    def step(self, state, inputs, dt):
        """
        Compute one Implicit Euler integration step for the CSTR.

        For dCA/dt = (FL/V)*CA_in - (FL/V + K)*CA
        Implicit Euler gives:
            CA_new = (CA_old + dt*(FL/V)*CA_in) / (1 + dt*(FL/V + K))

        This method OVERRIDES the parent's abstract step() method.

        Parameters
        ----------
        state : dict
            Current state {'CA', 'CB', 'TL', 'TC'}.
        FL : float
            Feed volumetric flow (m3/h).
        FC : float
            Coolant volumetric flow (m3/h).
        dt : float
            Time step (h).

        Returns
        -------
        dict
            New state {'CA', 'CB', 'TL', 'TC'} after one time step.
        """
        # --- Unpack current state ---
        CA = state['CA']
        TL = state['TL']
        TC = state['TC']
        FL = inputs['FL']
        FC = inputs['FC']

        # --- Unpack physical parameters ---
        H      = self.params['H']
        rho_L  = self.params['rho_L']
        rho_C  = self.params['rho_C']
        Cp_L   = self.params['Cp_L']
        Cp_C   = self.params['Cp_C']
        V_tank = self.params['V_tank']
        V_jkt  = self.params['V_jkt']

        # --- Unpack inlet conditions ---
        CA_in = self.inlet['CA_in']
        TL_in = self.inlet['TL_in']
        TC_in = self.inlet['TC_in']

        K = self.arrhenius(TL)          # reaction rate at current temperature
        Q = self.heat_flow(TL, TC)      # heat removed by coolant

        # Concentration of A (Implicit Euler) ---
        CA_new = (CA + dt * (FL / V_tank) * CA_in) / \
                 (1 + dt * (FL / V_tank + K))

        # Concentration of B (pure stoichiometry, A → B) ---
        CB_new = CA_in - CA_new

        # Reactor liquid temperature (Implicit Euler)
        TL_new = (TL + dt * (
                    (FL / V_tank) * TL_in               # convective inlet
                    - Q / (V_tank * rho_L * Cp_L)       # heat removed to jacket
                    - K * H * CA_new / (rho_L * Cp_L)   # heat of reaction
                 )) / (1 + dt * FL / V_tank)

        # Coolant temperature (Implicit Euler)
        TC_new = (TC + dt * (
                    (FC / V_jkt) * TC_in                # convective inlet
                    + Q / (V_jkt * rho_C * Cp_C)        # heat gained from reactor
                 )) / (1 + dt * FC / V_jkt)

        # --- Return new state as dictionary ---
        return {'CA': CA_new, 'CB': CB_new, 'TL': TL_new, 'TC': TC_new}

# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Simulator."""

import numpy as np
from scipy.linalg import det

from ..core.operators import Hamiltonian
from ..utils.type_value_check import (
    _check_input_type,
    _check_int_type,
    _check_mq_type,
    _check_seed,
    _check_value_should_not_less,
)
from .available_simulator import SUPPORTED_SIMULATOR
from .backend_base import BackendBase
from .mq_blas import MQBlas
from .mqsim import MQSim


def get_supported_simulator():
    """
    Get simulator name that supported by MindQuantum.

    Returns:
        list, The supported simulator list.
    """
    return list(SUPPORTED_SIMULATOR)


class Simulator:
    r"""
    Quantum simulator that simulates quantum circuit.

    MindQuantum provides multiple simulation backends, each with different
    state representations, memory characteristics, and feature sets. Choose
    the backend that best fits your use case:

    - **mqvector** -- Full state vector simulator. The default and most
      full-featured backend. Memory scales as :math:`O(2^n)`. Supports all
      gates, gradient computation (adjoint differentiation and parameter-shift
      rule), and noise simulation (via parameter-shift rule).
    - **mqmatrix** -- Density matrix simulator. Memory scales as
      :math:`O(4^n)`. Natively supports noise channels and mixed-state
      operations such as :meth:`entropy`, :meth:`purity`,
      :meth:`get_partial_trace`, and :meth:`get_pure_state_vector`.
      Does not support ``circ_left`` or ``simulator_left`` in
      :meth:`get_expectation_with_grad`.
    - **mqmps** -- Matrix Product State (tensor network) simulator.
      Memory scales as :math:`O(n \chi^2)` where :math:`\chi` is the bond
      dimension. Efficient for circuits with limited entanglement; results
      may be approximate for highly entangled states.
    - **stabilizer** -- Clifford tableau simulator. Memory scales as
      :math:`O(n^2)`. Extremely efficient for Clifford-only circuits but
      restricted to Clifford gates (H, S, CNOT, etc.). Does not support
      parameterized gates, gradient computation, or density matrix operations.
    - **mqvector_gpu** -- GPU-accelerated state vector simulator. Same
      capabilities as ``mqvector`` but runs on NVIDIA GPUs. Requires
      CUDA 11 or higher.
    - **mqvector_cq** -- State vector simulator powered by NVIDIA cuQuantum
      SDK. Same capabilities as ``mqvector_gpu`` but leverages cuQuantum
      for optimized performance. Requires a CUDA build with
      ``ENABLE_CUQUANTUM=ON`` and the cuQuantum SDK.
    - **mqvector_npu** -- Device-resident Ascend state vector simulator.
      Supports ``complex64`` only, with no CPU fallback or implicit precision
      conversion. Supports measurement/reset, noise trajectories, observables,
      adjoint gradients and exact parameter-shift rules for supported gates.
      Requires an Ascend-enabled build and runtime; importing MindQuantum does
      not initialize an NPU. Density-matrix-only operations are unsupported.

    Use :func:`mindquantum.simulator.get_supported_simulator` to list backends
    available in your current environment.

    Note:
        The CPU backends parallelize with OpenMP. The number of threads used for an
        operation grows with the size of the simulated state (one thread per 8192
        amplitudes), up to the OpenMP thread limit, which defaults to the number of
        CPU cores. Set the environment variable ``OMP_NUM_THREADS`` before starting
        Python to lower that limit, for example on a shared host or on a many-core
        server where the default is more than the memory bandwidth can feed.

    Args:
        backend (str): which backend you want. The supported backend can be found
            in :data:`SUPPORTED_SIMULATOR`.
        n_qubits (int): number of qubits for the simulator. Default: ``None``.
        seed (int): the random seed for this simulator, if ``None``, seed will generate
            by `numpy.random.randint`. Default: ``None``.
        dtype (mindquantum.dtype): the data type of simulator. Supports
            ``mindquantum.complex64`` and ``mindquantum.complex128``.
            Default: ``None`` (uses ``complex128``, except ``mqvector_npu``
            which defaults to and only supports ``complex64``).
        \*\*kwargs: Other arguments.

            - device_id (int): Logical device ordinal for ``mqvector_npu``. Default: ``0``.

    Raises:
        TypeError: if `backend` is not str.
        TypeError: if `n_qubits` is not int.
        TypeError: if `seed` is not int.
        ValueError: if `backend` is not supported.
        ValueError: if `n_qubits` is negative.
        ValueError: if `seed` is less than 0 or greater than :math:`2^{23} - 1`.

    Examples:
        >>> from mindquantum.algorithm.library import qft
        >>> from mindquantum.simulator import Simulator
        >>> sim = Simulator('mqvector', 2)
        >>> sim.apply_circuit(qft(range(2)))
        >>> sim.get_qs()
        array([0.5+0.j, 0.5+0.j, 0.5+0.j, 0.5+0.j])
    """

    # pylint: disable=keyword-arg-before-vararg
    def __init__(self, backend, n_qubits=None, *args, seed=None, dtype=None, **kwargs):
        """Initialize a Simulator object."""
        if isinstance(backend, BackendBase):
            self.backend = backend
        else:
            _check_input_type('backend', str, backend)
            _check_int_type('n_qubits', n_qubits)
            _check_value_should_not_less('n_qubits', 0, n_qubits)
            if seed is None:
                seed = np.random.randint(1, 2**23)
            _check_seed(seed)
            self.backend = SUPPORTED_SIMULATOR.py_class(backend)(backend, n_qubits, seed, dtype, *args, **kwargs)

    def __str__(self):
        """Return a string representation of the object."""
        return self.backend.__str__()

    def __repr__(self):
        """Return a string representation of the object."""
        return self.backend.__repr__()

    @property
    def dtype(self):
        """Get data type of simulator."""
        return self.backend.dtype

    @property
    def n_qubits(self):
        """
        Get simulator qubit.

        Returns:
            int, the qubit number of simulator.
        """
        return self.backend.n_qubits

    def apply_circuit(self, circuit, pr=None):
        """
        Apply a circuit on this simulator.

        Args:
            circuit (Circuit): The quantum circuit you want to apply on this simulator.
            pr (Union[ParameterResolver, dict, numpy.ndarray, list, numbers.Number]): The
                parameter resolver for this circuit. If the circuit is not parameterized,
                this arg should be ``None``. Default: ``None``.

        Returns:
            MeasureResult or None, if the circuit has measure gate, then return a MeasureResult,
            otherwise return None.

        Examples:
            >>> import numpy as np
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.core.gates import H
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 2)
            >>> sim.apply_circuit(Circuit().un(H, 2))
            >>> sim.apply_circuit(Circuit().ry('a', 0).ry('b', 1), np.array([1.1, 2.2]))
            >>> sim
            mqvector simulator with 2 qubits  (little endian).
            Current quantum state:
            -0.0721702531972066¦00⟩
            -0.30090405886869676¦01⟩
            0.22178317006196263¦10⟩
            0.9246947752567126¦11⟩
            >>> sim.apply_circuit(Circuit().measure(0).measure(1))
            shots: 1
            Keys: q1 q0│0.00     0.2         0.4         0.6         0.8         1.0
            ───────────┼───────────┴───────────┴───────────┴───────────┴───────────┴
                     11│▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                       │
            {'11': 1}
        """
        return self.backend.apply_circuit(circuit, pr)

    def apply_gate(self, gate, pr=None, diff=False):
        """
        Apply a gate on this simulator, can be a quantum gate or a measurement operator.

        Args:
            gate (BasicGate): The gate you want to apply.
            pr (Union[numbers.Number, numpy.ndarray, ParameterResolver, list]): The
                parameter for parameterized gate. Default: ``None``.
            diff (bool): Whether to apply the derivative gate on this simulator. Default: ``False``.

        Returns:
            int or None, if the gate if a measure gate, then return a collapsed state, Otherwise
            return None.

        Raises:
            TypeError: if `gate` is not a BasicGate.
            ValueError: if any qubit of `gate` is higher than simulator qubits.
            ValueError: if `gate` is parameterized, but no parameter supplied.
            TypeError: the `pr` is not a ParameterResolver if `gate` is parameterized.

        Examples:
            >>> import numpy as np
            >>> from mindquantum.core.gates import RY, Measure
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 1)
            >>> sim.apply_gate(RY('a').on(0), np.pi/2)
            >>> sim.get_qs()
            array([0.70710678+0.j, 0.70710678+0.j])
            >>> sim.apply_gate(Measure().on(0))
            1
            >>> sim.get_qs()
            array([0.+0.j, 1.+0.j])
        """
        return self.backend.apply_gate(gate, pr, diff)

    def apply_hamiltonian(self, hamiltonian: Hamiltonian):
        """
        Apply hamiltonian to a simulator, this hamiltonian can be hermitian or non hermitian.

        Note:
            The quantum state may be not a normalized quantum state after apply hamiltonian.

        Args:
            hamiltonian (Hamiltonian): the hamiltonian you want to apply.

        Examples:
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.core.operators import QubitOperator, Hamiltonian
            >>> from mindquantum.simulator import Simulator
            >>> import scipy.sparse as sp
            >>> sim = Simulator('mqvector', 1)
            >>> sim.apply_circuit(Circuit().h(0))
            >>> sim.get_qs()
            array([0.70710678+0.j, 0.70710678+0.j])
            >>> ham1 = Hamiltonian(QubitOperator('Z0'))
            >>> sim.apply_hamiltonian(ham1)
            >>> sim.get_qs()
            array([ 0.70710678+0.j, -0.70710678+0.j])
            >>> sim.reset()
            >>> ham2 = Hamiltonian(sp.csr_matrix([[1, 2], [3, 4]]))
            >>> sim.apply_hamiltonian(ham2)
            >>> sim.get_qs()
            array([1.+0.j, 3.+0.j])
        """
        self.backend.apply_hamiltonian(hamiltonian)

    def astype(self, dtype, seed=None):
        """
        Convert simulator to other data type.

        Note:
            The quantum state will copied from origin simulator.

        Args:
            dtype (mindquantum.dtype): the data type of new simulator.
            seed (int): the seed of new simulator. Default: ``None``.
        """
        if seed is None:
            seed = np.random.randint(1, 2**23)
        _check_seed(seed)
        _check_mq_type(dtype)
        return Simulator(self.backend.astype(dtype, seed=seed), self.n_qubits)

    def copy(self):
        """
        Copy this simulator.

        Returns:
            Simulator, a copy version of this simulator.

        Examples:
            >>> from mindquantum.core.gates import RX
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 1)
            >>> sim.apply_gate(RX(1).on(0))
            >>> sim2 = sim.copy()
            >>> sim2.apply_gate(RX(-1).on(0))
            >>> sim2
            mqvector simulator with 1 qubit (little endian).
            Current quantum state:
            1¦0⟩
        """
        return self.__class__(self.backend.copy(), None)

    # pylint: disable=too-many-arguments
    def get_expectation(self, hamiltonian, circ_right=None, circ_left=None, simulator_left=None, pr=None):
        r"""
        Get expectation of the given hamiltonian. The hamiltonian could be non hermitian.

        This method is designed to calculate the expectation shown as below.

        .. math::

            E = \left<\varphi\right|U_l^\dagger H U_r \left|\psi\right>

        where :math:`U_l` is circ_left, :math:`U_r` is circ_right, :math:`H` is hams
        and :math:`\left|\psi\right>` is the current quantum state of this simulator,
        and :math:`\left|\varphi\right>` is the quantum state of `simulator_left`.

        Note:
            The input circuits only participate in the expectation calculation and will not change
            the current quantum state of this simulator.

        Args:
            hamiltonian (Hamiltonian): The hamiltonian you want to get expectation.
            circ_right (Circuit): The :math:`U_r` circuit described above. If it is ``None``,
                we will use empty circuit. Default: ``None``.
            circ_left (Circuit): The :math:`U_l` circuit described above. If it is ``None``,
                then it will be the same as ``circ_right``. Default: ``None``.
            simulator_left (Simulator): The simulator that contains :math:`\left|\varphi\right>`. If
                ``None``, then :math:`\left|\varphi\right>` is assumed to be equals to :math:`\left|\psi\right>`.
                Default: ``None``.
            pr (Union[Dict[str, numbers.Number], ParameterResolver]): the
                variable value of circuit. Default: ``None``.

        Returns:
            numbers.Number, the expectation value.

        Examples:
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.core.operators import QubitOperator, Hamiltonian
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 1)
            >>> sim.apply_circuit(Circuit().ry(1.2, 0))
            >>> ham = Hamiltonian(QubitOperator('Z0'))
            >>> sim.get_expectation(ham)
            (0.36235775447667357+0j)
            >>> sim.get_expectation(ham, Circuit().rx('a', 0), Circuit().ry(2.3, 0), pr={'a': 2.4})
            (-0.25463350745693886+0.8507316752782879j)
            >>> sim1, sim2 = Simulator('mqvector', 1), Simulator('mqvector', 1)
            >>> sim1.apply_circuit(Circuit().ry(1.2, 0).rx(2.4, 0))
            >>> sim2.apply_circuit(Circuit().ry(1.2, 0).ry(2.3, 0))
            >>> sim1.apply_hamiltonian(ham)
            >>> from mindquantum.simulator import inner_product
            >>> inner_product(sim2, sim1)
            (-0.25463350745693886+0.8507316752782879j)
        """
        if self.backend.name == "stabilizer":
            if any([circ_left, simulator_left, pr]):
                raise ValueError("Stabilizer backend only supports hamiltonian and circ_right for get_expectation.")
            return self.backend.get_expectation(hamiltonian, circ_right)
        return self.backend.get_expectation(hamiltonian, circ_right, circ_left, simulator_left, pr)

    # pylint: disable=too-many-arguments
    def get_expectation_with_grad(
        self,
        hams,
        circ_right,
        circ_left=None,
        simulator_left=None,
        parallel_worker=None,
        pr_shift=False,
    ):
        r"""
        Get a function that return the forward value and gradient w.r.t circuit parameters.

        This method is designed to calculate the expectation and its gradient shown as below.

        .. math::

            E = \left<\varphi\right|U_l^\dagger H U_r \left|\psi\right>

        where :math:`U_l` is circ_left, :math:`U_r` is circ_right, :math:`H` is hams
        and :math:`\left|\psi\right>` is the current quantum state of this simulator,
        and :math:`\left|\varphi\right>` is the quantum state of `simulator_left`.

        Note:
            The input circuits only participate in the expectation and gradient calculation and will not change
            the current quantum state of this simulator.
            The ``mqvector_npu`` backend snapshots circuits and Hamiltonians when creating this operator.
            Its adjoint method requires unitary deterministic gates. Noisy gradients are single-trajectory
            estimates of exact parameter-shift derivatives; average independent evaluations to reduce variance.
            NPU batches execute sequentially because individual device kernels already use the available cores.

        Args:
            hams (Union[:class:`~.core.operators.Hamiltonian`, List[:class:`~.core.operators.Hamiltonian`]]):
                A :class:`~.core.operators.Hamiltonian` or a list of :class:`~.core.operators.Hamiltonian` that
                need to get expectation.
            circ_right (:class:`~.core.circuit.Circuit`): The :math:`U_r` circuit described above.
            circ_left (:class:`~.core.circuit.Circuit`): The :math:`U_l` circuit described above.
                By default, this circuit will be ``none``, and in this situation, :math:`U_l` will be equals to
                :math:`U_r`. Default: ``None``.
            simulator_left (:class:`~.simulator.Simulator`): The simulator that
                contains :math:`\left|\varphi\right>`. If ``None``, then :math:`\left|\varphi\right>` is
                assumed to be equals to :math:`\left|\psi\right>`. Default: ``None``.
            parallel_worker (int): The parallel worker numbers. The parallel workers can handle
                batch in parallel threads. For ``mqvector_npu`` this must be positive when set, but does not
                create CPU thread pools. Default: ``None``.
            pr_shift (bool): Whether or not to use parameter-shift rule. Available in state vector simulators.
                It will be enabled automatically when circuit contains noise channel. Noted that not every gate
                uses the same shift value π/2, so the gradient of FSim gate and parameterized custom gate will be
                calculated by finite difference method with gap 0.001 on CPU/GPU. ``mqvector_npu`` instead uses
                exact gate-local rules (including controlled rotations, U3, FSim, and Givens), and rejects
                parameterized custom gates and Rn rather than substituting finite differences. Default: ``False``.

        Returns:
            GradOpsWrapper, a grad ops wrapper than contains information to generate this grad ops.

        Examples:
            >>> import numpy as np
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.core.operators import QubitOperator, Hamiltonian
            >>> from mindquantum.simulator import Simulator
            >>> circ = Circuit().ry('a', 0)
            >>> ham = Hamiltonian(QubitOperator('Z0'))
            >>> sim = Simulator('mqvector', 1)
            >>> grad_ops = sim.get_expectation_with_grad(ham, circ)
            >>> grad_ops(np.array([1.0]))
            (array([[0.54030231+0.j]]), array([[[-0.84147098+0.j]]]))
            >>> sim1 = Simulator('mqvector', 1)
            >>> prep_circ = Circuit().h(0)
            >>> ansatz = Circuit().ry('a', 0).rz('b', 0).ry('c', 0)
            >>> sim1.apply_circuit(prep_circ)
            >>> sim2 = Simulator('mqvector', 1)
            >>> ham = Hamiltonian(QubitOperator(""))
            >>> grad_ops = sim2.get_expectation_with_grad(ham, ansatz, Circuit(), simulator_left=sim1)
            >>> f, g = grad_ops(np.array([7.902762e-01, 2.139225e-04, 7.795934e-01]))
            >>> f
            array([[0.99999989-7.52279618e-05j]])
        """
        if self.backend.name == "mqmatrix":
            if circ_left is not None:
                raise ValueError("Density matrix simulator doesn't support circ_left.")
            if simulator_left is not None:
                raise ValueError("Density matrix simulator doesn't support simulator_left.")
        return self.backend.get_expectation_with_grad(
            hams,
            circ_right,
            circ_left,
            (simulator_left.backend if simulator_left is not None else None),
            parallel_worker,
            pr_shift,
        )

    def get_qs(self, ket=False):
        """
        Get current quantum state of this simulator.

        For state vector simulator, returns quantum state in state vector representation.
        For density matrix simulator, returns quantum state in density matrix representation.

        The quantum state can optionally be returned in ket (Dirac notation) format.
        For mixed states, it will be represented as a probability weighted sum of pure states.

        Args:
            ket (bool): Whether to return the quantum state in ket format or not.
                Default: ``False``.

        Returns:
            Union[numpy.ndarray, str], The current quantum state.
            If ket is True, returns string representation in ket notation.
            For state vector simulator, returns 1D array or ket string of state vector.
            For density matrix simulator, returns 2D array or ket string of density matrix.

        Examples:
            >>> from mindquantum.algorithm.library import qft
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 2)
            >>> sim.apply_circuit(qft(range(2)))
            >>> sim.get_qs()
            array([0.5+0.j, 0.5+0.j, 0.5+0.j, 0.5+0.j])
        """
        return self.backend.get_qs(ket)

    def reset(self):
        """
        Reset simulator to zero state.

        Examples:
            >>> from mindquantum.algorithm.library import qft
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 2)
            >>> sim.apply_circuit(qft(range(2)))
            >>> sim.reset()
            >>> sim.get_qs()
            array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j])
        """
        self.backend.reset()

    def sampling(self, circuit, pr=None, shots=1, seed=None):
        """
        Sample the measure qubit in circuit.

        Note:
            - The input circuit only participates in the sampling process and will not change
              the current quantum state of this simulator.
            - The sampling results are represented in little-endian order by default (e.g., '01' means q1=0, q0=1).
              If big-endian order is needed, use ``MeasureResult.reverse_endian()`` method.

        Args:
            circuit (Circuit): The circuit that you want to evolve and sample.
            pr (Union[None, dict, ParameterResolver]): The parameter
                resolver for this circuit, if this circuit is a parameterized circuit.
                Default: ``None``.
            shots (int): How many shots you want to sample this circuit. Default: ``1``.
            seed (int): Random seed for random sampling. If ``None``, seed will be a random
                int number. Default: ``None``.

        Returns:
            MeasureResult, the measure result of sampling. The bit strings in the result are in little-endian order.

        Examples:
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.core.gates import Measure
            >>> from mindquantum.simulator import Simulator
            >>> circ = Circuit().ry('a', 0).ry('b', 1)
            >>> circ += Measure('q0_0').on(0)
            >>> circ += Measure('q0_1').on(0)
            >>> circ += Measure('q1').on(1)
            >>> sim = Simulator('mqvector', circ.n_qubits)
            >>> res = sim.sampling(circ, {'a': 1.1, 'b': 2.2}, shots=100, seed=42)
            >>> res
            shots: 100
            Keys: q1 q0_1 q0_0│0.00   0.122       0.245       0.367        0.49       0.612
            ──────────────────┼───────────┴───────────┴───────────┴───────────┴───────────┴
                           000│▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒
                              │
                           011│▒▒▒▒▒▒▒▒▒
                              │
                           100│▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                              │
                           111│▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒
                              │
            {'000': 18, '011': 9, '100': 49, '111': 24}
        """
        return self.backend.sampling(circuit=circuit, pr=pr, shots=shots, seed=seed)

    def set_qs(self, quantum_state):
        """
        Set quantum state for this simulation.

        Args:
            quantum_state (numpy.ndarray): the quantum state that you want.

        Examples:
            >>> import numpy as np
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 1)
            >>> sim.get_qs()
            array([1.+0.j, 0.+0.j])
            >>> sim.set_qs(np.array([1, 1]))
            >>> sim.get_qs()
            array([0.70710678+0.j, 0.70710678+0.j])
        """
        self.backend.set_qs(quantum_state)

    def get_partial_trace(self, qubits_to_trace):
        """
        Calculate the partial trace of current density matrix.

        Args:
            qubits_to_trace (Union[int, list[int]]): Specific which qubits (subsystems) to trace over.

        Returns:
            numpy.ndarray, the partial trace of current density matrix.

        Examples:
            >>> from mindquantum.core.circuit import Circuit
            >>> from mindquantum.simulator import Simulator
            >>> circ = Circuit().h(0).x(1, 0)
            >>> sim = Simulator('mqmatrix', 2)
            >>> sim.apply_circuit(circ)
            >>> mat = sim.get_partial_trace(0)
            >>> mat
            array([[0.5-0.j, 0. -0.j],
                   [0. +0.j, 0.5-0.j]])
        """
        return self.backend.get_partial_trace(qubits_to_trace)

    def get_reduced_density_matrix(self, kept_qubits) -> np.ndarray:
        """
        Get the reduced density matrix of specified qubits by performing partial trace over other qubits.

        Note:
            - The order of qubits in the input list does not affect the result.
            - The returned density matrix follows little-endian ordering (e.g., for a 2-qubit state,
              the basis states are ordered as ¦00⟩, ¦01⟩, ¦10⟩, ¦11⟩ where ¦01⟩ means q1=0, q0=1).

        Args:
            kept_qubits (Union[int, List[int]]): The indices of qubits to keep,
                can be a single integer or a list of integers.

        Returns:
            numpy.ndarray, The reduced density matrix of the specified qubits.

        Examples:
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 2)
            >>> sim.apply_circuit(Circuit().h(0).x(1,0))
            >>> # Get reduced density matrix of qubit 1
            >>> rho_1 = sim.get_reduced_density_matrix([1])
            >>> print(rho_1)
            [[0.5+0.j 0.0+0.j]
             [0.0+0.j 0.5+0.j]]
        """
        return self.backend.get_reduced_density_matrix(kept_qubits)

    def entropy(self):
        r"""
        Calculate the von Neumann entropy of current quantum state.

        Definition of von Neumann entropy :math:`S` shown as below.

        .. math::

            S(\rho) = -\text{tr}(\rho \ln \rho)

        where :math:`\rho` is density matrix.

        Returns:
            numbers.Number, the von Neumann entropy of current quantum state.

        Examples:
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqmatrix', 1)
            >>> sim.set_qs([[0.5, 0], [0, 0.5]])
            >>> sim.entropy()
            0.6931471805599453
        """
        return self.backend.entropy()

    def purity(self):
        r"""
        Calculate the purity of current quantum state.

        Definition of purity :math:`\gamma` shown as below.

        .. math::

            \gamma \equiv \text{tr}(\rho^2)

        where :math:`\rho` is density matrix.

        Returns:
            numbers.Number, the purity of current quantum state.

        Examples:
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqmatrix', 1)
            >>> sim.set_qs([[0.5, 0], [0, 0.5]])
            >>> sim.purity()
            0.5
        """
        return self.backend.purity()

    def get_pure_state_vector(self):
        r"""
        Get state vector if current density matrix is pure.

        The relation between density matrix :math:`\rho` and state vector
        :math:`\left| \psi \right>` shown as below.

        .. math::

            \rho = \left| \psi \right>\!\left< \psi \right|

        Note that the state vector :math:`\left| \psi \right>` may have an
        arbitrary global phase :math:`e^{i\phi}`.

        Returns:
            numpy.ndarray, a state vector calculated from current density matrix.

        Examples:
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqmatrix', 1)
            >>> sim.set_qs([[0.5, 0.5], [0.5, 0.5]])
            >>> sim.get_pure_state_vector()
            array([0.70710678+0.j, 0.70710678+0.j])
        """
        return self.backend.get_pure_state_vector()

    def get_qs_of_qubits(self, qubits, ket=False) -> np.ndarray:
        """
        Get current reduced quantum state of specified qubits in this simulator.

        The reduced quantum state is obtained by performing partial trace over other qubits.
        If the resulting state is pure, it returns state vector, while for mixed states,
        it returns density matrix.

        It can optionally be returned in ket (Dirac notation) format.
        For mixed states, it will be represented as a probability weighted sum of pure states.

        Note:
            - The order of qubits in the input list does not affect the result.
            - The returned quantum state follows little-endian ordering (e.g., in ket notation,
              ¦01⟩ means q1=0, q0=1).

        Args:
            qubits (Union[int, List[int]]): The qubits to observe. Can be a single
                integer or a list of integers.
            ket (bool): Whether to return the quantum state in ket notation string.
                Default: False.

        Returns:
            Union[np.ndarray, str], If ket is True, return string representation of
                quantum state. If ket is False and the state is pure, return state
                vector as numpy array. If the state is mixed, return density matrix.

        Examples:
            >>> from mindquantum.simulator import Simulator
            >>> sim = Simulator('mqvector', 2)
            >>> sim.apply_circuit(Circuit().h(0).x(1,0))
            >>> # Get state vector of qubit 0
            >>> state_0 = sim.get_qs_of_qubits(0)
            >>> state_0
            array([[0.5+0.j, 0. +0.j],
                  [0. +0.j, 0.5+0.j]])
            >>> # Get ket string representation of qubit 1
            >>> state_1 = sim.get_qs_of_qubits(1, ket=True)
            >>> state_1
            '1/2¦1⟩ + 1/2¦0⟩ (mixed state)'
        """
        return self.backend.get_qs_of_qubits(qubits, ket)


def inner_product(bra_simulator: Simulator, ket_simulator: Simulator):
    """
    Calculate the inner product of two state that in the given simulator.

    Args:
        bra_simulator (Simulator): The simulator that serve as bra state.
        ket_simulator (Simulator): The simulator that serve as ket state.

    Returns:
        numbers.Number, the inner product of two quantum state.

    Examples:
        >>> from mindquantum.core.gates import RX, RY
        >>> from mindquantum.simulator import inner_product, Simulator
        >>> bra_simulator = Simulator('mqvector', 1)
        >>> bra_simulator.apply_gate(RY(1.2).on(0))
        >>> ket_simulator = Simulator('mqvector', 1)
        >>> ket_simulator.apply_gate(RX(2.3).on(0))
        >>> inner_product(bra_simulator, ket_simulator)
        (0.33713923320500694-0.5153852888544989j)
    """
    _check_input_type('bra_simulator', Simulator, bra_simulator)
    _check_input_type('ket_simulator', Simulator, ket_simulator)
    if bra_simulator.n_qubits != ket_simulator.n_qubits:
        raise ValueError(
            "Two simulator should have same quantum state, "
            f"but get {bra_simulator.n_qubits} and {ket_simulator.n_qubits}."
        )
    if bra_simulator.backend.name != ket_simulator.backend.name:
        raise ValueError("The backend of two simulator should be same.")
    if bra_simulator.dtype != ket_simulator.dtype:
        raise TypeError(
            f"Data type of two simulator are different: bra_simulator is {bra_simulator.dtype}, "
            f"while ket_simulator is {ket_simulator.dtype}."
        )
    if isinstance(bra_simulator.backend, MQSim):
        return MQBlas.inner_product(bra_simulator.backend, ket_simulator.backend)
    if bra_simulator.backend.name == 'mqvector_npu':
        return bra_simulator.backend.inner_product(ket_simulator.backend)
    raise NotImplementedError(f"inner_product for backend {bra_simulator.backend} not implement.")


# pylint: disable=too-many-branches
def fidelity(rho: np.ndarray, sigma: np.ndarray):
    r"""
    Calculate the fidelity of two quantum states.

    Definition of quantum state fidelity shown as below.

    .. math::

        F(\rho, \sigma) = \left( \text{tr} \sqrt{\sqrt{\rho} \sigma \sqrt{\rho}} \right)^2

    where :math:`\rho` and :math:`\sigma` are density matrices.

    If both :math:`\rho` and :math:`\sigma` are pure, :math:`\rho=\left|\psi_\rho\right>\!\left<\psi_\rho\right|`
    and :math:`\sigma=\left|\psi_\sigma\right>\!\left<\psi_\sigma\right|`, then

    .. math::

        F(\rho, \sigma) = \left| \left< \psi_\rho \middle| \psi_\sigma \right> \right|^2

    Besides, mixing state vector with density matrix as input is also supported.

    Args:
        rho (np.ndarray): One of the quantum state. Support both state vector and density matrix.
        sigma (np.ndarray): Another quantum state. Support both state vector and density matrix.

    Returns:
        numbers.Number, the fidelity of two quantum states.

    Examples:
        >>> from mindquantum.core.circuit import Circuit
        >>> from mindquantum.simulator import Simulator, fidelity
        >>> circ = Circuit().h(0).x(1, 0)
        >>> sim = Simulator('mqmatrix', 2)
        >>> sim.apply_circuit(circ)
        >>> rho = sim.get_qs()
        >>> sim.reset()
        >>> sigma = sim.get_qs()
        >>> fidelity(rho, sigma)
        0.5000000000000001
    """
    if isinstance(rho, list):
        rho = np.array(rho)
    if isinstance(sigma, list):
        sigma = np.array(sigma)
    _check_input_type('rho', np.ndarray, rho)
    _check_input_type('sigma', np.ndarray, sigma)
    if rho.shape[0] != sigma.shape[0]:
        raise ValueError("the size of two quantum state not match with each other.")
    for qs in (rho, sigma):  # pylint: disable=invalid-name
        if np.log2(qs.shape[0]) % 1 != 0:
            raise ValueError(f"quantum state size {qs.shape[0]} is not power of 2")
        if qs.ndim == 1:
            if not np.allclose(np.sum(np.abs(qs) ** 2), 1, atol=1e-6):
                raise ValueError("state vector must be normalized.")
        elif qs.ndim == 2:
            if qs.shape[0] != qs.shape[1]:
                raise ValueError("the row of matrix is not equal to column.")
            if not np.allclose(qs, qs.T.conj(), atol=1e-6):
                raise ValueError("density matrix must be hermitian.")
            if (qs.diagonal() < 0).any():
                raise ValueError("the diagonal terms in density matrix cannot be negative.")
            if not np.allclose(np.real(np.trace(qs)), 1, atol=1e-6):
                raise ValueError("the trace of density matrix must equal to 1.")
        else:
            raise ValueError(f"input quantum state requires a vector or matrix, but get shape {rho.shape}.")
    if rho.ndim == 1 and sigma.ndim == 1:
        return np.abs(np.inner(rho.conj().T, sigma)) ** 2
    if rho.ndim == 1 and sigma.ndim == 2:
        return np.real(rho.conj().T @ sigma @ rho)
    if rho.ndim == 2 and sigma.ndim == 1:
        return np.real(sigma.conj().T @ rho @ sigma)
    return np.real(np.trace(rho @ sigma) + 2 * np.sqrt(det(rho) * det(sigma)))


__all__ = ['Simulator', 'get_supported_simulator', 'inner_product', 'fidelity']

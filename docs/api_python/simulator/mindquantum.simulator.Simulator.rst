mindquantum.simulator.Simulator
================================

.. py:class:: mindquantum.simulator.Simulator(backend, n_qubits=None, seed=None, dtype=None, **kwargs)

    模拟量子线路的量子模拟器。

    MindQuantum 提供了多种模拟后端，每种后端具有不同的状态表示、内存特性和功能集。
    请根据实际需求选择合适的后端：

    - **mqvector** -- 全态矢量模拟器。默认且功能最完整的后端。内存消耗为 :math:`O(2^n)`。
      支持所有量子门、梯度计算（伴随微分法和 parameter-shift rule）以及含噪声模拟（通过
      parameter-shift rule）。
    - **mqmatrix** -- 密度矩阵模拟器。内存消耗为 :math:`O(4^n)`。原生支持噪声信道和
      混合态操作，如 :meth:`entropy`、:meth:`purity`、:meth:`get_partial_trace` 和
      :meth:`get_pure_state_vector`。在 :meth:`get_expectation_with_grad` 中不支持
      ``circ_left`` 和 ``simulator_left``。
    - **mqmps** -- 矩阵乘积态（张量网络）模拟器。内存消耗为 :math:`O(n \chi^2)`，其中
      :math:`\chi` 为键维度。对纠缠度有限的线路非常高效；对于高度纠缠态，结果可能是近似的。
    - **stabilizer** -- Clifford tableau 模拟器。内存消耗为 :math:`O(n^2)`。对于
      仅包含 Clifford 门（H、S、CNOT 等）的线路非常高效，但仅限于 Clifford 门。
      不支持含参量子门、梯度计算和密度矩阵操作。
    - **mqvector_gpu** -- GPU 加速的态矢量模拟器。与 ``mqvector`` 具有相同的功能，
      但在 NVIDIA GPU 上运行。需要 CUDA 11 或更高版本。
    - **mqvector_cq** -- 基于 NVIDIA cuQuantum SDK 的态矢量模拟器。与 ``mqvector_gpu``
      具有相同的功能，但利用 cuQuantum 进行优化。需要使用 ``ENABLE_CUQUANTUM=ON`` 构建，
      并正确安装 cuQuantum SDK。
    - **mqvector_npu** -- 设备常驻的昇腾 NPU 态矢量模拟器。仅支持 ``complex64``，
      无 CPU 回退或隐式精度转换。支持测量/重置、含噪轨迹、可观测量、伴随梯度以及受支持门的精确
      parameter-shift 规则。需要启用昇腾支持的构建版本与运行时环境；导入 MindQuantum 不会初始化
      NPU。不支持仅限密度矩阵的操作。

    使用 :func:`mindquantum.simulator.get_supported_simulator` 查看当前环境中可用的后端。

    .. note::
        CPU 后端使用 OpenMP 并行。每个操作使用的线程数随模拟的量子态规模增长（每 8192 个振幅一个线程），
        上限为 OpenMP 线程数限制，该限制默认为 CPU 核数。若需降低该上限（例如在共享主机或核数超过
        内存带宽所能支撑的大型服务器上），请在启动 Python 之前设置环境变量 ``OMP_NUM_THREADS``。

    参数：
        - **backend** (str) - 想要的后端。通过调用 `get_supported_simulator()` 可以返回支持的后端。
        - **n_qubits** (int) - 量子模拟器的量子比特数量。默认值： ``None``。
        - **seed** (int) - 模拟器的随机种子，如果为 ``None``，种子将由 `numpy.random.randint` 生成。默认值： ``None``。
        - **dtype** (mindquantum.dtype) - 模拟器的数据类型。支持 ``mindquantum.complex64`` 和
          ``mindquantum.complex128``。默认值： ``None`` （使用 ``complex128``，但 ``mqvector_npu``
          默认且仅支持 ``complex64``）。
        - **\*\*kwargs** - 其他参数。

          - **device_id** (int) - ``mqvector_npu`` 所使用的逻辑设备号。默认值： ``0``。

    异常：
        - **TypeError** - 如果 `backend` 不是str。
        - **TypeError** - 如果 `n_qubits` 不是int。
        - **TypeError** - 如果 `seed` 不是int。
        - **ValueError** - 如果不支持 `backend` 。
        - **ValueError** - 如果 `n_qubits` 为负数。
        - **ValueError** - 如果 `seed` 小于0或大于 :math:`2^{23} - 1` 。

    .. py:method:: apply_circuit(circuit, pr=None)

        在模拟器上应用量子线路。

        参数：
            - **circuit** (Circuit) - 要应用在模拟器上的量子线路。
            - **pr** (Union[ParameterResolver, dict, numpy.ndarray, list, numbers.Number]) - 线路的ParameterResolver。如果线路不含参数，则此参数应为None。默认值： ``None``。

        返回：
            MeasureResult或None，如果线路具有测量门，则返回MeasureResult，否则返回None。

    .. py:method:: apply_gate(gate, pr=None, diff=False)

        在此模拟器上应用门，可以是量子门或测量算子。

        参数：
            - **gate** (BasicGate) - 要应用的门。
            - **pr** (Union[numbers.Number, numpy.ndarray, ParameterResolver, list]) - 含参门的参数。默认值： ``None``。
            - **diff** (bool) - 是否在模拟器上应用导数门。默认值： ``False``。

        返回：
            int或None，如果是该门是测量门，则返回坍缩态，否则返回None。

        异常：
            - **TypeError** - 如果 `gate` 不是BasicGate。
            - **ValueError** - 如果 `gate` 的某个量子比特大于模拟器本身的量子比特。
            - **ValueError** - 如果 `gate` 是含参的，但没有提供参数。
            - **TypeError** - 如果 `gate` 是含参的，但 `pr` 不是ParameterResolver。

    .. py:method:: apply_hamiltonian(hamiltonian)

        将hamiltonian应用到模拟器上，这个hamiltonian可以是hermitian或non hermitian。

        .. note::
            应用hamiltonian后，量子态可能不是归一化量子态。

        参数：
            - **hamiltonian** (Hamiltonian) - 想应用的hamiltonian。

    .. py:method:: astype(dtype, seed=None)

        将模拟器转化给定的数据类型。

        .. note::
            量子模拟器中的状态将从原始模拟器中复制。

        参数：
            - **dtype** (mindquantum.dtype) - 新模拟器的数据类型。
            - **seed** (int) - 新模拟器的随机数种子。默认值： ``None``。

    .. py:method:: copy()

        复制模拟器。

        返回：
            模拟器，当前模拟器的副本。

    .. py:method:: dtype
        :property:

        返回模拟器的数据类型。

    .. py:method:: entropy()

        计算当前量子态的冯诺伊曼熵。

        冯诺伊曼熵 :math:`S` 的定义如下。

        .. math::
            S(\rho) = -\text{tr}(\rho \ln \rho)

        其中 :math:`\rho` 是密度矩阵。

        返回：
            numbers.Number，当前量子态的冯诺伊曼熵。

    .. py:method:: get_expectation(hamiltonian, circ_right=None, circ_left=None, simulator_left=None, pr=None)

        得到给定hamiltonian的期望。hamiltonian可能是非厄米共轭的。该方法旨在计算期望值，如下所示：

        .. math::

            E = \left<\varphi\right|U_l^\dagger H U_r \left|\psi\right>

        其中 :math:`U_l` 是circ_left，:math:`U_r` 是circ_right，:math:`H` 是hams，:math:`\left|\psi\right>` 是模拟器当前的量子态，:math:`\left|\varphi\right>` 是 `simulator_left` 的量子态。

        .. note::
            传入的线路仅参与期望值计算，不会改变模拟器当前的量子态。

        参数：
            - **hamiltonian** (Hamiltonian) - 想得到期望的hamiltonian。
            - **circ_right** (Circuit) - 表示 :math:`U_r` 的线路。如果为 ``None``，则选择空线路。默认值： ``None``。
            - **circ_left** (Circuit) - 表示 :math:`U_l` 的线路。如果为 ``None``，则将设置成 ``circ_right`` 一样的线路。默认值： ``None``。
            - **simulator_left** (Simulator) - 包含 :math:`\left|\varphi\right>` 的模拟器。如果无，则 :math:`\left|\varphi\right>` 被假定等于 :math:`\left|\psi\right>`。默认值： ``None``。
            - **pr** (Union[Dict[str, numbers.Number], ParameterResolver]) - 线路中的参数。默认值： ``None``.

        返回：
            numbers.Number，期望值。

    .. py:method:: get_expectation_with_grad(hams, circ_right, circ_left=None, simulator_left=None, parallel_worker=None, pr_shift=False)

        获取一个返回前向值和关于线路参数梯度的函数。该方法旨在计算期望值及其梯度，如下所示：

        .. math::

            E = \left<\varphi\right|U_l^\dagger H U_r \left|\psi\right>

        其中 :math:`U_l` 是circ_left，:math:`U_r` 是circ_right，:math:`H` 是hams，:math:`\left|\psi\right>` 是模拟器当前的量子态，:math:`\left|\varphi\right>` 是 `simulator_left` 的量子态。

        .. note::
            传入的线路仅参与期望值和梯度的计算，不会改变模拟器当前的量子态。
            ``mqvector_npu`` 后端在创建该算子时会对线路和哈密顿量生成快照。其伴随微分要求幺正确定性门；
            含噪梯度为精确 parameter-shift 导数的单轨迹估计，可通过对多次独立评估取平均来降低方差。
            由于单个设备内核已使用可用核心，NPU 批处理按顺序执行。

        参数：
            - **hams** (Union[:class:`~.core.operators.Hamiltonian`, List[:class:`~.core.operators.Hamiltonian`]]) - 需要计算期望的 :class:`~.core.operators.Hamiltonian` 或者一组 :class:`~.core.operators.Hamiltonian`。
            - **circ_right** (:class:`~.core.circuit.Circuit`) - 上述 :math:`U_r` 电路。
            - **circ_left** (:class:`~.core.circuit.Circuit`) - 上述 :math:`U_l` 电路，默认情况下，这个线路将为 ``None``，在这种情况下， :math:`U_l` 将等于 :math:`U_r` 。默认值： ``None``。
            - **simulator_left** (:class:`~.simulator.Simulator`) - 包含 :math:`\left|\varphi\right>` 的模拟器。如果无，则 :math:`\left|\varphi\right>` 被假定等于 :math:`\left|\psi\right>`。默认值： ``None``。
            - **parallel_worker** (int) - 并行器数目。并行器可以在并行线程中处理batch。对于 ``mqvector_npu``，设置时须为正整数，但不会创建 CPU 线程池。默认值： ``None``。
            - **pr_shift** (bool) - 是否使用 parameter-shift rule。在态矢量模拟器中可用，当电路包含噪声信道时该参数将自动启用。请注意，并非所有门都适用于相同移位值 π/2，因此 CPU/GPU 上 FSim 门和自定义含参门的梯度将通过有限差分法计算（差分步长为 0.001）；而 ``mqvector_npu`` 对受支持门（包括受控旋转门、U3、FSim 和 Givens）使用精确局部参数平移规则，并拒绝自定义含参门和 Rn 门，不会替换为有限差分。默认值： ``False``。

        返回：
            GradOpsWrapper，一个包含生成梯度算子信息的梯度算子包装器。

    .. py:method:: get_partial_trace(qubits_to_trace)

        计算当前密度矩阵的偏迹。

        参数：
            - **qubits_to_trace** (Union[int, list[int]]) - 对哪些量子比特（子系统）求偏迹。

        返回：
            numpy.ndarray，密度矩阵的偏迹。

    .. py:method:: get_pure_state_vector()

        若当前密度矩阵是纯态，则获得相应的态矢量。

        密度矩阵 :math:`\rho` 和态矢量 :math:`\left| \psi \right>` 的关系如下。

        .. math::

            \rho = \left| \psi \right>\!\left< \psi \right|

        注意：态矢量 :math:`\left| \psi \right>` 可能包含一个任意的全局相位 :math:`e^{i\phi}`。

        返回：
            numpy.ndarray，由当前纯态密度矩阵计算出的态矢量。

    .. py:method:: get_qs(ket=False)

        获取模拟器的当前量子态。

        对于态矢量模拟器，返回态矢量的量子态表示。对于密度矩阵模拟器，返回密度矩阵的量子态表示。

        可选择返回以ket（狄拉克符号）形式表示的量子态。
        对于密度矩阵模拟器，如果是混态，则会通过各个纯态的概率加权和来表示。

        参数：
            - **ket** (bool) - 是否以ket格式返回量子态。默认值： ``False``。

        返回：
            Union[numpy.ndarray, str]，当前量子态。
            如果ket为True，返回ket格式的字符串表示。
            对于态矢量模拟器，返回一维数组或态矢量的ket字符串。
            对于密度矩阵模拟器，返回二维数组或密度矩阵的ket字符串。

    .. py:method:: get_qs_of_qubits(qubits, ket=False)

        获取当前模拟器中指定量子比特的约化量子态。

        约化量子态是通过对其他量子比特进行偏迹运算得到的。如果得到的是纯态，返回态矢量，混态则返回密度矩阵。

        可选择返回以ket（狄拉克符号）形式表示的约化量子态，如果是混态，则会通过各个纯态的概率加权和来表示。

        .. note::
            - 输入量子比特的顺序不会影响返回结果。
            - 返回的量子态采用小端序（例如：在ket表示中，¦01⟩表示q1=0，q0=1）。

        参数：
            - **qubits** (Union[int, List[int]]) - 想要观察的量子比特。可以是单个整数或整数列表。
            - **ket** (bool) - 是否以 ket 字符串格式返回量子态。默认值： ``False``。

        返回：
            Union[numpy.ndarray, str]，如果 ket 为 True，返回量子态的字符串表示。如果 ket 为 False 且状态为纯态，返回态矢量的 numpy 数组。如果状态为混态，返回密度矩阵。

    .. py:method:: get_reduced_density_matrix(kept_qubits)

        通过对其余量子比特执行偏迹运算，得到指定量子比特的约化密度矩阵。

        .. note::
            - 输入量子比特的顺序不会影响返回结果。
            - 返回的密度矩阵采用小端序（例如：对于2量子比特系统，基态的顺序为 ¦00⟩, ¦01⟩, ¦10⟩, ¦11⟩，其中 ¦01⟩ 表示 q1=0, q0=1）。

        参数：
            - **kept_qubits** (Union[int, List[int]]) - 想要获取约化密度矩阵的目标量子比特，可以指定单个量子比特或多个量子比特的列表。

        返回：
            numpy.ndarray，目标量子比特的约化密度矩阵。

    .. py:method:: n_qubits()
        :property:

        获取模拟器的量子比特数。

        返回：
            int，当前模拟器的量子比特数。

    .. py:method:: purity()

        计算当前量子态的纯度。

        纯度 :math:`\gamma` 的定义如下所示。

        .. math::

            \gamma \equiv \text{tr}(\rho^2)

        其中 :math:`\rho` 是密度矩阵。

        返回：
            numbers.Number，当前量子态的纯度。

    .. py:method:: reset()

        将模拟器重置为0态。

    .. py:method:: sampling(circuit, pr=None, shots=1, seed=None)

        在线路中对测量比特进行采样。

        .. note::
            - 传入的线路仅参与采样过程，不会改变模拟器当前的量子态。
            - 采样结果默认使用小端序表示（例如：'01'表示q1=0, q0=1）。如果需要大端序表示，可以使用 ``MeasureResult.reverse_endian()`` 方法。

        参数：
            - **circuit** (Circuit) - 要进行演化和采样的电路。
            - **pr** (Union[None, dict, ParameterResolver]) - 线路的parameter resolver，如果线路是含参线路则需要提供pr。默认值： ``None``。
            - **shots** (int) - 采样线路的次数。默认值： ``1``。
            - **seed** (int) - 采样的随机种子。如果为None，则种子将是随机的整数。默认值： ``None``。

        返回：
            MeasureResult，采样的统计结果，结果中的比特串采用小端序表示。

    .. py:method:: set_qs(quantum_state)

        设置模拟器的量子态。

        参数：
            - **quantum_state** (numpy.ndarray) - 想设置的量子态。

import logging
import math
import collections
import matplotlib.pyplot as plt
import numpy

from dataclasses import dataclass
from netqasm.sdk.classical_communication.socket import Socket
from netqasm.sdk.connection import BaseNetQASMConnection
from netqasm.sdk.epr_socket import EPRSocket

from squidasm.run.stack.run import run
from squidasm.sim.stack.common import LogManager
from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta
from squidasm.util import create_two_node_network, get_qubit_state
from squidasm.util.routines import (
    measXY,
    recv_float,
    recv_int,
    recv_remote_state_preparation,
    remote_state_preparation,
    send_float,
    send_int,
)


@dataclass
class BQCProgramParams:
    # For Grover we don’t really need alpha / beta, but keep them
    # so you can still reuse the tutorial if you want.
    alpha: float = 0.0
    beta: float = 0.0

    # blind phases for 4 qubits
    theta1: float = 0.0
    theta4: float = 0.0

    # random bits for 4 qubits
    r1: int = 0
    r2: int = 0
    r3: int = 0
    r4: int = 0

    dummy: int = 0

    @classmethod
    def generate_random_params(cls,n2, n3):
        """Random θ_j ∈ {0, π/4, …, 7π/4} and random r_j ∈ {0,1}."""
        params = cls()
        choices = [k * numpy.pi / 4 for k in range(8)]
        
        params.theta1 = 0
        params.theta2 = n2 * numpy.pi/4
        params.theta3 = n3 * numpy.pi/4
        params.theta4 = 0
        params.r1 = 0
        params.r2 = numpy.random.randint(0, 2)
        params.r3 = numpy.random.randint(0, 2)
        params.r4 = 0

        # For Grover we’ll just hard-code the logical angles later,
        # but keep alpha/beta as placeholders.
        params.alpha = 0.0
        params.beta = 0.0
        return params


class ClientProgram(Program):
    PEER_NAME = "Server"

    def __init__(self, params: BQCProgramParams):
        self.logger = LogManager.get_stack_logger(self.__class__.__name__)

        # blind phases
        self.theta1 = 0
        self.theta2 = params.theta2
        self.theta3 = params.theta3
        self.theta4 = 0

        # random bits
        self.r1 = 0
        self.r2 = params.r2
        self.r3 = params.r3
        self.r4 = 0

    @property
    def meta(self) -> ProgramMeta:
        return ProgramMeta(
            name="grover_bqc_program",
            csockets=[self.PEER_NAME],
            epr_sockets=[self.PEER_NAME],
            max_qubits=4,
        )

    def run(self, context: ProgramContext):
        csocket = context.csockets[self.PEER_NAME]
        epr_socket = context.epr_sockets[self.PEER_NAME]
        connection = context.connection

        # 4 blind input states |θ_j>
        p1 = remote_state_preparation(epr_socket, self.theta1)
        p2 = remote_state_preparation(epr_socket, self.theta2)
        p3 = remote_state_preparation(epr_socket, self.theta3)
        p4 = remote_state_preparation(epr_socket, self.theta4)
        yield from connection.flush()
        self.logger.info("Remote state preparation for 4 qubits finished.")
        p1, p2, p3, p4 = map(int, (p1, p2, p3, p4))

        # --- ORACLE MEASUREMENTS on qubits 2 and 3 ---
        # Grover tag x = 01 => base angles φ2, φ3
        phi2 = - math.pi / 2.0
        phi3 = math.pi

        delta2 = phi2 - self.theta2 + (p2 + self.r2) * math.pi
        delta3 = phi3 - self.theta3 + (p3 + self.r3) * math.pi

        self.logger.info(f"Sending delta2 = {delta2}, delta3 = {delta3}")
        send_float(csocket, delta2)
        send_float(csocket, delta3)

        # receive measurement results for qubits 2 and 3
        m2 = yield from recv_int(csocket)
        m3 = yield from recv_int(csocket)
        self.logger.info(f"Received m2 = {m2}, m3 = {m3}")

        # --- READOUT MEASUREMENTS on qubits 1 and 4 ---
        phi1 = math.pi / 2.0
        phi4 = math.pi / 2.0

        delta1 = phi1 - self.theta1 + (p1 + self.r1) * math.pi
        delta4 = phi4 - self.theta4 + (p4 + self.r4) * math.pi

        self.logger.info(f"Sending delta1 = {delta1}, delta4 = {delta4}")
        send_float(csocket, delta1)
        send_float(csocket, delta4)

        # receive outputs for qubits 1 and 4
        m1 = yield from recv_int(csocket)
        m4 = yield from recv_int(csocket)
        self.logger.info(f"Received m1 = {m1}, m4 = {m4}")

        # logical outputs: correct for random bits r1, r4
        x0 = (m1 + self.r1) % 2   # first Grover output bit
        x1 = (m4 + self.r4) % 2   # second Grover output bit

        return {
            "delta1": delta1 / math.pi,
            "delta2": delta2 / math.pi,
            "delta3": delta3 / math.pi,
            "delta4": delta4 / math.pi,
            "p1": p1, "p2": p2, "p3": p3, "p4": p4,
            "m1": m1, "m2": m2, "m3": m3, "m4": m4,
            "x0": x0, "x1": x1,
        }


class ServerProgram(Program):
    PEER_NAME = "Client"

    def __init__(self):
        self.logger = LogManager.get_stack_logger(self.__class__.__name__)

    @property
    def meta(self) -> ProgramMeta:
        return ProgramMeta(
            name="grover_bqc_program",
            csockets=[self.PEER_NAME],
            epr_sockets=[self.PEER_NAME],
            max_qubits=4,
        )

    def run(self, context: ProgramContext):
        csocket: Socket = context.csockets[self.PEER_NAME]
        epr_socket: EPRSocket = context.epr_sockets[self.PEER_NAME]
        connection: BaseNetQASMConnection = context.connection

        # receive 4 blind qubits from client
        q1 = recv_remote_state_preparation(epr_socket)
        q2 = recv_remote_state_preparation(epr_socket)
        q3 = recv_remote_state_preparation(epr_socket)
        q4 = recv_remote_state_preparation(epr_socket)

        # --- build 4-qubit cluster ---
        # TODO: adjust CZ pattern to match the exact graph in your challenge PDF.
        q1.cphase(q2)
        q2.cphase(q3)
        q3.cphase(q4)
        # If the cluster has extra edges (e.g. 1–4 or 2–4) add them here:
        # q2.cphase(q4)
        # q1.cphase(q4)

        yield from connection.flush()
        self.logger.info("Remote state prep + CZ for 4-qubit cluster finished.")

        # --- ORACLE MEASUREMENTS on qubits 2 and 3 ---
        delta2 = yield from recv_float(csocket)
        delta3 = yield from recv_float(csocket)
        self.logger.info(f"Received delta2 = {delta2}, delta3 = {delta3}")

        s2 = measXY(q2, delta2)
        s3 = measXY(q3, delta3)
        yield from connection.flush()

        send_int(csocket, int(s2))
        send_int(csocket, int(s3))
        self.logger.info(f"Sent m2 = {s2}, m3 = {s3}")

        # --- READOUT MEASUREMENTS on qubits 1 and 4 ---
        delta1 = yield from recv_float(csocket)
        delta4 = yield from recv_float(csocket)
        self.logger.info(f"Received delta1 = {delta1}, delta4 = {delta4}")

        # Optional: store final states on output qubits before measurement
        final_dm1 = get_qubit_state(q1, "Server")
        final_dm4 = get_qubit_state(q4, "Server")

        s1 = measXY(q1, delta1)
        s4 = measXY(q4, delta4)

        yield from connection.flush()
        send_int(csocket, int(s1))
        send_int(csocket, int(s4))
        self.logger.info(f"Sent m1 = {s1}, m4 = {s4}")

        return {"final_dm1": final_dm1, "final_dm4": final_dm4}


if __name__ == "__main__":
    # Create a network configuration
    cfg = create_two_node_network(node_names=["Client", "Server"])

    # Number of shots per configuration
    NUM_SHOTS = 100

    # Probability matrices (n2, n3)
    P00 = numpy.zeros((4, 4))
    P01 = numpy.zeros((4, 4))
    P10 = numpy.zeros((4, 4))
    P11 = numpy.zeros((4, 4))

    # Sweep over n2, n3
    for n2 in range(4):
        for n3 in range(4):

            print("\n======================")
            print(f"Running for n2={n2}, n3={n3}")
            print("======================")

            # Generate BQC parameters
            bqc_params = BQCProgramParams.generate_random_params(n2, n3)

            # Fixed values
            bqc_params.theta1 = 0.0
            bqc_params.theta4 = 0.0

            # Create programs
            client_program = ClientProgram(bqc_params)
            server_program = ServerProgram()

            # Hide logs
            client_program.logger.setLevel(logging.ERROR)
            server_program.logger.setLevel(logging.ERROR)

            # Run NUM_SHOTS times
            client_results_list, server_results_list = run(
                config=cfg,
                programs={"Server": server_program, "Client": client_program},
                num_times=NUM_SHOTS,
            )

            # Count outputs
            counts = collections.Counter()
            for res in client_results_list:
                out = f"{res['x0']}{res['x1']}"
                counts[out] += 1

            # Normalize
            total = sum(counts[b] for b in ["00", "01", "10", "11"])
            total = total if total > 0 else 1

            P00[n2, n3] = counts["00"] / total
            P01[n2, n3] = counts["01"] / total
            P10[n2, n3] = counts["10"] / total
            P11[n2, n3] = counts["11"] / total

            print(f"P(00)={P00[n2,n3]:.3f}, P(01)={P01[n2,n3]:.3f}, "
                  f"P(10)={P10[n2,n3]:.3f}, P(11)={P11[n2,n3]:.3f}")


    # ============================================================
    # 3D GROUPED BAR PLOT (like your reference figure)
    # ============================================================

    from mpl_toolkits.mplot3d import Axes3D
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Flatten probability arrays in Φ(n2,n3) order
    Z00 = P00.flatten()
    Z01 = P01.flatten()
    Z10 = P10.flatten()
    Z11 = P11.flatten()

    # Create the Φ(n2,n3) labels
    labels = [f"Φ({n2},{n3})" for n2 in range(4) for n3 in range(4)]

    N = len(labels)
    x = numpy.arange(N)

    # Group offset for four bars
    dx = 0.15
    w = dx

    x00 = x - 1.5*dx
    x01 = x - 0.5*dx
    x10 = x + 0.5*dx
    x11 = x + 1.5*dx

    # Plot 4 bars per Φ point
    ax.bar(x00, Z00, zs=0, zdir='y', width=w, color='blue',  alpha=0.9, label='|00⟩')
    ax.bar(x01, Z01, zs=1, zdir='y', width=w, color='green', alpha=0.9, label='|01⟩')
    ax.bar(x10, Z10, zs=2, zdir='y', width=w, color='purple',alpha=0.9, label='|10⟩')
    ax.bar(x11, Z11, zs=3, zdir='y', width=w, color='red',   alpha=0.9, label='|11⟩')

    # Y-axis for measurement outcomes
    ax.set_ylim(-0.5, 3.5)
    ax.set_yticks([0,1,2,3])
    ax.set_yticklabels(["00", "01", "10", "11"])

    # X-axis for Φ(n2,n3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")

    ax.set_zlabel("Probability")
    ax.set_title("Blind Grover Output Probabilities for Φ(n2,n3)")

    plt.tight_layout()
    plt.show()
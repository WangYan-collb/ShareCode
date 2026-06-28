from simulation_utilities.setup import *
import traci


def run():
    traci.start(sumoCmd)
    traci.setOrder(4)
    step = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        step += 1
        # print("Simulation step:", step)
    traci.close()

import os

from RL_torch import main
if __name__ == '__main__':
    current_directory = os.getcwd()
    main('DDPG','Train',current_directory,True)
import os
from pathlib import Path


def count_files_with_substring(directory, substring):
    count = 0
    for filename in os.listdir(directory):
        if filename.find(substring) != -1:
            count += 1
    return count


def create_result(RL_algorithm,current_directory):
    run_dir = os.path.join(current_directory, '/{}/results'.format(RL_algorithm))


    if not os.path.exists(run_dir):
        os.makedirs(run_dir)
    substring = "run"

    file_count = count_files_with_substring(run_dir, substring)
    print(f"文件夹 {run_dir} 下文件名中包含 '{substring}' 的文件数量为: {file_count}")

    curr_run = "run%i" % (file_count + 1)

    run_dir = os.path.join(run_dir, '/{}'.format(curr_run))
    if not os.path.exists(run_dir):
        os.makedirs(run_dir)
    return run_dir

# Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
# Project Developers. See the top-level COPYRIGHT file for details.

import os
import sys
import argparse
import shlex
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from script.benchmark.bench_utilities import add_cmd, add_msg, add_srun_cmd, set_up_batch_header, add_parameter_msg
from script.utilities import create_dir, parse_float_list, parse_range

def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number

def parse_options():
    # Set up argument parsing
    parser = argparse.ArgumentParser(description='Generate a batch shell script for ClaMS '
                                                 'HPC clustering of antibody sequences '
                                                 'with ANARCI distance.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    cwd = os.getcwd() #Assumes we are running from the build directory

    # Build directory to run things from
    parser.add_argument('-b', '--build_dir', type=str, 
                        default=f'{cwd}',
                        help='Path to directory to run everything from. '
                             'This should be set to the path to the build directory. '
                             'Default is the current working directory.')

    # For input point (feature) data
    parser.add_argument('-p', '--point_path',
                        required=True,
                        help='Path to the point data file')

    # For distance function
    parser.add_argument('--region_names', type=str, default='full',
                        help = 'Comma separated list of antibody sequence region names or positions '
                               'to consider in ANARCI distance calculation.')

    # For NN-Descent (DNND)
    parser.add_argument('-k', '--nng_k', type=int, default=50,
                        help='#of neighbors to have when constructing'
                             'a KNNG value.')
    parser.add_argument('--neodnnd_threads', type=int, default=2,
                        help='Number of threads to use for NEO-DNND.')
    parser.add_argument('--neodnnd_replicate_rate', type=float, default=0.0,
                        help='The replicate rate for NEO-DNND. See NEO-DNND\'s documentation for details.')
    parser.add_argument('--nng_r', type=float, default=0.5,
                        help='The r (sampling) parameter for KNNG construction.')
    parser.add_argument('--nng_delta', type=float, default=0.0001,
                        help='The delta parameter (termination condition) for KNNG construction.')

    parser.add_argument('-G', '--input_dnnd_ds_path', default='',
                        help='Path to an already constructed DNND PM datastore. '
                             'If specified, skip the DNND step.')

    # KNNG backup
    parser.add_argument('-R', '--backup_knng', action='store_true',
                        help='Backup the KNNG datastore after DNND step.')

    # Metric Forest Completion (MFC)
    parser.add_argument('-f', '--mfc_lcc_sample_rate', default='1.0',
                        dest='mfc_lcc_sample_rate', action='store', type=float,
                        help='Sample rate for sampling points in the LCC for MFC step.')

    # Approximate Minimum Spanning Tree (AMST)
    parser.add_argument('-a', '--amst_approx_bound', default='1.1',
                        dest='amst_approx_bound_range', action='store', type=str,
                        help='Approximation bound for AMST. Single value or comma '
                             'separated list of values (e.g., 1.1,1.2,1.4).')

    # For HDBSCAN
    # Min cluster size, conmma separated list of min cluster sizes, or range of min cluster sizes
    parser.add_argument('-m', '--min_cluster_size', default='5',
                        dest='min_cluster_size_range',
                        action='store', type=str,
                        help='Minimum cluster size. Single value or, comma separated list '
                             'of values or range of values (e.g., 5,10,15 or 5-15)')
    # Min samples
    parser.add_argument('-s', '--min_samples', type=int, default=-1,
                        dest='min_samples',
                        help='min_sample value for calculating core distance. '
                             'If -1 is given, core distance is not calculated.')

    # For evaluation
    parser.add_argument('-g', '--ground_truth_path', default=None,
                        help='Path to the ground truth data file for evaluating clustering quality.')
    # By default (with no -y flag), will keep using the python script for cluster evaluation,
    # Use the -y flag to use a YGM calculation instead
    parser.add_argument('-y', '--ygm_cluster_eval', action='store_true',
                        help='Use YGM cluster evaluation calculation.')
    parser.add_argument('-z', '--dummy_cluster_id', action='store_true',
                        help='Assign a singleton cluster to each noise point in the clustering result.')
    parser.add_argument('--cluster_noise_points', action='store_true',
                        help='Enable clustering of noise points after the main clustering process.')

    # For output
    parser.add_argument('-o', '--output_root_dir',
                        default=f'{cwd}/anarci_clustering_outputs',
                        help='Path to the root of output directories. '
                             'Outputs will write to output_root_dir/job_name.')
    parser.add_argument('-j', '--job_name', type=str, default=None,
                        help='Job name. Outputs will write to output_root_dir/job_name. '
                             'If none provided, the current time will be used.')
    parser.add_argument('-w', '--work_dir', type=str, default=None,
                        help='Work directory for intermediate files.'
                            'This must be a location shared by all jobs and MPI processes.'
                            'If none provided, will use output_root_dir/job_name/temp.')

    # Default MPI size for all stages. The optional KNNG backup uses DNND's size.
    parser.add_argument('-N', '--num_nodes', type=positive_int, default=1,
                        help='Default number of nodes for each MPI stage')
    parser.add_argument('-T', '--num_tasks_per_node', type=positive_int, default=32,
                        help='Default number of MPI tasks per node for each stage')
    for stage, label in (('dnnd', 'DNND and KNNG backup'),
                         ('mfc', 'MFC'),
                         ('amst', 'AMST'),
                         ('clustering', 'ClaMS clustering'),
                         ('ygm-eval', 'YGM clustering evaluation')):
        parser.add_argument(f'--{stage}-nodes', type=positive_int,
                            help=f'Number of nodes for {label}; defaults to -N')
        parser.add_argument(f'--{stage}-tasks-per-node', type=positive_int,
                            help=f'MPI tasks per node for {label}; defaults to -T')

    # Submit the job
    parser.add_argument('-S', '--submit_job', action='store_true',
                        help='Submit the batch job to the scheduler')
    parser.add_argument('-B', '--sbatch_opts', type=str,
                        default='-- --time=01:00:00 --account=clmshls',
                        help='Additional options to pass to sbatch (e.g., time limit and '
                             'bank name) when submitting a batch job. Must start with \'--\'' 
                             'to avoid a parse error, e.g., -B "-- --time=01:00:00 '
                             '--account=clmshls"')


    # Executables
    parser.add_argument('-D', '--dnnd_exe', type=str, default=None,
                        help='Path to the DNND executable.')
    parser.add_argument('--pm_datastore_copy_exe', type=str, default=None,
                        help='Path to the PM datastore copy executable.')
    parser.add_argument('-M', '--mfc_exe', type=str, default=None,
                        help='Path to the MFC executable.')
    parser.add_argument('-A', '--amst_exe', type=str, default=None,
                        help='Path to the AMST executable.')
    parser.add_argument('-C', '--clustering_exe', type=str, default=None,
                        help='Path to the HPC clustering executable.')
    parser.add_argument('-E', '--evaluator_exe', type=str, default=None,
                        help='Path to the clustering evaluation executable.')
    parser.add_argument('--noise_point_clustering_exe', type=str, default=None,
                        help='Path to the noise point assigner executable.')
    parser.add_argument('--serialize_pm_cluster_data_exe', type=str, default=None,
                        help='Path to the PM cluster data serialization executable.')

    # Etc
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print verbose outputs.')

    options = parser.parse_args()

    # Default directories and executables if none provided
    if options.dnnd_exe is None:
        options.dnnd_exe = f'{options.build_dir}/antibody_distance_example/build_knng_neo_anarci_dist'
    if options.pm_datastore_copy_exe is None:
        options.pm_datastore_copy_exe = f'{options.build_dir}/src/tools/copy_pm_datastore'
    if options.mfc_exe is None:
        options.mfc_exe = f'{options.build_dir}/antibody_distance_example/bridge_edges_anarci_dist'
    if options.amst_exe is None:
        options.amst_exe = f'{options.build_dir}/src/mst/build_amst'
    if options.clustering_exe is None:
        options.clustering_exe = f'{options.build_dir}/src/clustering/run_distributed_hdbscan_clustering'
    if options.evaluator_exe is None:
        if options.ygm_cluster_eval:
            options.evaluator_exe = f'{options.build_dir}/tpls/clams-cc/build/src/clustering_metrics_no_mi'
        else:
            options.evaluator_exe = f'{options.build_dir}/../script/benchmark/evaluate_clustering_quality.py'
    if options.noise_point_clustering_exe is None:
        options.noise_point_clusteirng_exe = f'{options.build_dir}/src/clustering/cluster_noise_points'
    if options.serialize_pm_cluster_data_exe is None:
        options.serialize_pm_cluster_data_exe = f'{options.build_dir}/src/clustering/serialize_pm_cluster_data'

    return options

def generate_job_name():
    time.sleep(2)
    return f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

stage_name_stack = []  # Stack to store stage names for logging
# Show stage start message and stack the name in stage_name_stack
# This function must be paired with a call to finish_stage() to properly log the end of the stage.

def start_stage(job_script, stage_name):
    job_script.write("echo\n")
    job_script.write(f"echo ================================\n")
    job_script.write(
        f"echo \"Start stage {stage_name}\": $(date \"+%Y/%m/%d %H:%M:%S\")\n")
    job_script.write(f"echo ================================\n")
    stage_name_stack.append(stage_name)  # Add the stage name to the queue

# Show stage finish message and pop the name from stage_name_stack


def finish_stage(job_script):
    if stage_name_stack:
        stage_name = stage_name_stack.pop()  # Get the last stage name from the stack
        job_script.write(
            f"echo \"Finished stage {stage_name}: $(date \"+%Y/%m/%d %H:%M:%S\")\"\n")
        job_script.write("echo\n")

# Function to generate the batch script
def gen_anarci_dist_bench_script(job_name, job_dir, work_dir,
                                    mpi_sizes,
                                    point_path, region_names,
                                    dnnd_exe, nng_k,
                                    nng_r, nng_delta,
                                    neodnnd_threads, neodnnd_replicate_rate,
                                    pm_datastore_copy_exe,
                                    backup_knng,
                                    mfc_exe, mfc_lcc_sample_rate,
                                    amst_exe, amst_approx_bound_list,
                                    clustering_exe,
                                    min_cluster_size_set_cmnds,
                                    min_samples,
                                    verbose=False,
                                    ground_truth_path=None,
                                    evaluator_exe=None,
                                    ygm_cluster_eval=False,
                                    input_dnnd_ds_path=''):


    create_dir(job_dir)
    job_script_path = f'{job_dir}/job.sh'

    # Open the output shell script file for writing
    with open(job_script_path, 'w') as job_script:

        # # Set up the batch script header
        # set_up_batch_header(job_script, job_name, job_dir, num_nodes)
        # job_script.write(f"echo \"Compute nodes: {num_nodes}\"\n")
        # job_script.write(f"echo \"Tasks per node: {num_tasks_per_node}\"\n")
        
        # Set up the batch script header
        active_stages = ['mfc', 'amst', 'clustering']
        if not input_dnnd_ds_path:
            active_stages.append('dnnd')
        if ground_truth_path and ygm_cluster_eval:
            active_stages.append('ygm_eval')
        allocation_nodes = max(mpi_sizes[stage][0] for stage in active_stages)
        allocation_tasks_per_node = max(mpi_sizes[stage][1]
                                        for stage in active_stages)
        set_up_batch_header(job_script, job_name, job_dir, allocation_nodes,
                            allocation_tasks_per_node)
        # add_cmd(f'cd {shlex.quote(os.getcwd())}', job_script)
        job_script.write(f"echo \"Allocated nodes: {allocation_nodes}\"\n")
        job_script.write(f"echo \"Allocated tasks per node: {allocation_tasks_per_node}\"\n")

        add_cmd(f'mkdir -p {work_dir}', job_script, True, False)

        # Run the DNND step
        if len(input_dnnd_ds_path) == 0:
            start_stage(job_script, "Build-kNNG")
            add_parameter_msg("kNNG-k", nng_k, job_script)
            dnnd_ds_path = f"{work_dir}/knng_pm_datastore"
            dnnd_batch_size = 2 ** 25
            verbose_flag = '-v' if verbose else ''
            # This is not the best way to set the number of threads for NEO-DNND, but it is a simple way to do it for now.
            dnnd_command = f'{dnnd_exe} -T {neodnnd_threads} -R {neodnnd_replicate_rate}'
            dnnd_command = (f"{dnnd_command} {verbose_flag} -k {nng_k} -r {nng_r} -d {nng_delta} "
                            f"-o {dnnd_ds_path} -b {dnnd_batch_size} -p {region_names} {point_path}")
            add_srun_cmd(*mpi_sizes['dnnd'], dnnd_command, job_script)
            finish_stage(job_script)
            if backup_knng:
                dnnd_ds_path_backup = f"{dnnd_ds_path}_backup"
                job_script.write(f"echo \"Backing up KNNG datastore\"\n")
                backup_knng_command = f"{pm_datastore_copy_exe} -s {dnnd_ds_path} -t {dnnd_ds_path_backup}"
                add_srun_cmd(*mpi_sizes['dnnd'], backup_knng_command, job_script)
        else:
            job_script.write(
                f"Using existing DNND datastore at {input_dnnd_ds_path}\n")
            dnnd_ds_path = input_dnnd_ds_path

        # Connect the CCs
        start_stage(job_script, "MFC")
        if mfc_lcc_sample_rate < 0 or mfc_lcc_sample_rate > 1:
            mfc_lcc_sample_rate = 1
        add_parameter_msg("LCC-Sample-Fraction", mfc_lcc_sample_rate, job_script)
        bridge_edge_path = f"{work_dir}/mfc_bridge_edges.txt"
        component_size_path = f"{work_dir}/knng_component_sizes.csv"
        mfc_command = f"{mfc_exe} -d {dnnd_ds_path} -b {bridge_edge_path} -c {component_size_path}"
        if 0 <= mfc_lcc_sample_rate and mfc_lcc_sample_rate < 1:
            mfc_command = f"{mfc_command} -s {mfc_lcc_sample_rate}"
        add_srun_cmd(*mpi_sizes['mfc'], mfc_command, job_script)
        finish_stage(job_script)

        # Convert to core distance
        # TODO: Implement
        if False and min_samples > 0:
            start_stage(job_script, "Convert2CoreDistance")
            knng_coredist_dir = f"{work_dir}/knng_coredist/"
            add_cmd(f'mkdir -p {knng_coredist_dir}', job_script)
            conv2coredist_cmd = f"./src/conv_knng_to_core_dist -i {dnnd_ds_path} -o {knng_coredist_dir}/knng.txt -m {min_samples}"
            add_cmd(conv2coredist_cmd, job_script)
            finish_stage(job_script)

        try_no = 0
        for amst_approx_bound in amst_approx_bound_list:
            # Run the AMST step
            start_stage(
                job_script, f"AMST, approx bound = {amst_approx_bound}")
            add_parameter_msg("AMST-ApproxBound",
                              amst_approx_bound, job_script)
            amst_ds_path = f"{work_dir}/amst_pm_datastore_a{amst_approx_bound}"
            amst_command = f"{amst_exe} -d {dnnd_ds_path} -b {bridge_edge_path} -p {amst_ds_path} -e {amst_approx_bound}"
            add_srun_cmd(*mpi_sizes['amst'], amst_command, job_script)
            finish_stage(job_script)

            # Run the HPC Clustering step
            for set_cmd in min_cluster_size_set_cmnds:
                # Set the min cluster size environment variable for this run
                add_cmd(set_cmd, job_script, False, False)

                start_stage(job_script, "ClaMS-HDBSCAN")
                add_parameter_msg("Min-Cluster-Size", "${MIN_CLUSTER_SIZE}", job_script)
                cluster_label_dir = f"{work_dir}/cluster_labels_a{amst_approx_bound}_m${{MIN_CLUSTER_SIZE}}/"
                cluster_tree_dir = f"{work_dir}/cluster_tree_a{amst_approx_bound}_m${{MIN_CLUSTER_SIZE}}/"
                verbose_flag = '-v' if verbose else ''
                hpc_clustering_command = (f"{clustering_exe} {verbose_flag} -i {amst_ds_path} -M "
                                        f" -m ${{MIN_CLUSTER_SIZE}} "
                                        f" -o {cluster_label_dir} "
                                        f" -c {cluster_tree_dir} ")
                add_srun_cmd(*mpi_sizes['clustering'], hpc_clustering_command, job_script)
                finish_stage(job_script)

                # Run the evaluation step
                if ground_truth_path is not None and ground_truth_path != '':

                    if ygm_cluster_eval:
                        job_script.write("echo \"Evaluating Clustering using YGM\"\n")
                        verbose_flag = " -v" if verbose else ""
                        evaluation_command = (f"{evaluator_exe} {verbose_flag} -p "
                                                f"-g {ground_truth_path} "
                                                f"{cluster_label_dir}")
                        add_srun_cmd(*mpi_sizes['ygm_eval'], evaluation_command, job_script)
                    else:
                        job_script.write(
                            "echo \"Evaluating Clustering using python script\"\n")
                        evaluation_command = (f"python3 {evaluator_exe} "
                                                f"-c {cluster_label_dir} "
                                                f"-g {ground_truth_path}")
                        add_cmd(evaluation_command, job_script)

            try_no += 1

    # If the file was not created, return an error
    if not os.path.exists(job_script_path):
        print(f"Error: Could not create the shell script {job_script_path}")
        exit(1)

    # Make the output script executable
    os.chmod(job_script_path, 0o755)

    return job_script_path


def main():
    # Parse the command line arguments
    opts = parse_options()
    # Remove '--' from opts.sbatch_opts if necessary
    if opts.sbatch_opts.startswith('--'):
        opts.sbatch_opts = opts.sbatch_opts[2:]

    mpi_sizes = {}
    for stage in ('dnnd', 'mfc', 'amst', 'clustering', 'ygm_eval'):
        nodes = getattr(opts, f'{stage}_nodes') or opts.num_nodes
        tasks_per_node = (getattr(opts, f'{stage}_tasks_per_node')
                          or opts.num_tasks_per_node)
        mpi_sizes[stage] = (nodes, tasks_per_node)

    if opts.job_name == "":
        opts.job_name = generate_job_name()
    print(f"Job name: {opts.job_name}")

    # Create the output directory
    job_dir = os.path.abspath(opts.output_root_dir + '/' + opts.job_name)
    print(f"Output directory: {job_dir}")

    # Scratch directory for intermediate files
    if opts.work_dir is None:
        opts.work_dir = os.path.abspath(job_dir + '/temp')
    print(f"Work directory: {opts.work_dir}")

    min_cluster_size_list = parse_range(opts.min_cluster_size_range)
    min_cluster_size_set_cmnds = [f'MIN_CLUSTER_SIZE={x}' for x in
                                  min_cluster_size_list]

    amst_approx_bound_list = parse_float_list(opts.amst_approx_bound_range)

    # Generate a benchmark batch script
    job_script = gen_anarci_dist_bench_script(opts.job_name, job_dir, 
                                                opts.work_dir,
                                                mpi_sizes,
                                                opts.point_path,
                                                opts.region_names,
                                                opts.dnnd_exe, opts.nng_k,
                                                opts.nng_r, opts.nng_delta,
                                                opts.neodnnd_threads, 
                                                opts.neodnnd_replicate_rate,
                                                opts.pm_datastore_copy_exe,
                                                opts.backup_knng,
                                                opts.mfc_exe, 
                                                opts.mfc_lcc_sample_rate,
                                                opts.amst_exe, 
                                                amst_approx_bound_list,
                                                opts.clustering_exe,
                                                min_cluster_size_set_cmnds,
                                                opts.min_samples,
                                                opts.verbose,
                                                opts.ground_truth_path,
                                                opts.evaluator_exe,
                                                opts.ygm_cluster_eval,
                                                opts.input_dnnd_ds_path)

    print(f"Generated batch script: {job_script}")

    job_submission_cmd = f"sbatch {opts.sbatch_opts} {job_script}"
    # Write job execution commands log
    with open(f'{job_dir}/info.txt', 'w') as f:
        f.write(f"Command executed by user:\n")
        f.write(' '.join(sys.argv))
        f.write('\n\n')
        f.write(f"To submit the job, run:\n{job_submission_cmd}\n")

    # Submit the job
    if opts.submit_job:
        print(f"Submit job: {job_script}")
        os.system(job_submission_cmd)
    else:
        print(f"To submit the job, run:\n{job_submission_cmd}\n")


if __name__ == '__main__':
    main()

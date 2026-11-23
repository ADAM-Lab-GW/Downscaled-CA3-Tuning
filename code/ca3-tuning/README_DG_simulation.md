
# Dentate Gyrus Simulation Using Spiking Neural Networks

This project models the hippocampal Dentate Gyrus (DG) utilizing spiking neural networks to investigate its role in neural processing and memory formation. The simulation is built upon the CARLsim6 framework, enabling large-scale, biologically detailed neural network simulations.

## Features

- **Biologically Detailed Modeling**: Replicates the intricate structure and function of the DG, including various neuron types and synaptic connections.
- **Extensibility**: Modular design allows for easy integration of additional components or modifications to existing models.

## Where to start?

If you want to start of by running a small model that contain 4 neuron groups with 1/1000x of original neuron count [already present in the repo as sample]
1. Install CARLSim6 from its git repository
2. Compile the executable file using
	```bash
	./runBuild.sh
	```
3. Make a folder to store your simulation results in `/data` e.g: results
3. Run the simulation using
	```bash
	./DG_simulation -n /data/configs/4groupvariant.csv -s /data/results -d
	```
4. You can find the files generated inside `/data/results`
\

## Installation

1. **Install Dependencies**:
   - **CARLsim6**: Follow the installation instructions provided in the [CARLsim6 repository](https://github.com/UCI-CARL/CARLsim6).
   - The version of CARLSim used in this project is 6.1

2. **Clone the Repository**:
Move to the projects folder of CARLSim6 and clone the repo there
   ```bash
   git clone https://github.com/ADAM-Lab-GW/DG_simulation.git
   cd DG_simulation
   ```

3. Based on where you installed it, there are some options you will need to add to your ~/.bashrc to determine where executable will be sent to. 
Because you may want to run this on a cluster machine that has separate space for running projects, you can set a separate directory for where a copy of the executable will be sent after the build.
Add the following to your `~/.bashrc`  

```
export CARLSIM6_SOURCE=/path/to/CARLsim6
export DG_PROJ=/path/to/this/project
export DG_BUILD=/path/to/project/build
export DG_RUN=/path/to/run/environment
```

Note that the build directory is a custom location where the build files will be stored. CARLsim6 has a separate build directory that contains a project folder (see the hello_world during the installation process)

## Usage

1. **Compile the executable**:
   ```bash
   ./runBuild.sh
   ```
   This script creates the executable file DG_simulation based on the experiment setup defined in `src/main_DG_simulation.cpp`

2. **Configure the Simulation Parameters**:
   Follow the README.md in the `data/config/` directory to set parameters such as neuron groups, counts, types, IZ parameters, connection parameters etc.

3. **Run the simulation**:
   Run the command ./DG_simulation -n <config_file.csv> -s <output_directory> -d 
	<config_file.csv> is the combined file generated from the neurons and connections files in step 2. 
	<output_directory> is the directory where all output files of the experiment will be saved
	-d is optional parameter for debugging



## License

This project is licensed under the BSD 3-Clause License. See the [LICENSE](./LICENSE) file for details.

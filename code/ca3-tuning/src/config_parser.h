#pragma once
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

using namespace std;

class ConfigParser {
    public:
        // Constructor that parses the config file
        ConfigParser(char* filePath) {
            parseConfigFile(filePath);
        }
        
        int getNumOfNeuronGroups() const {
            return Neuron_groups.size();
        }
        vector<float> getInputCurrent() const {
            return Input_currents;
        }
        vector<float> getBackgroundCurrent() const {
            return background_currents;
        }

        vector<int> getNeuronGroups() const {
            return Neuron_groups;
        }
        vector<int> getPopulationSizes() const {
            return Population_Sizes;
        }
        vector<int> getStimGroupSizes() const {
            return stim_group_sizes;
        }
        vector<int> getStimTimes() const {
            return stim_times;
        }
        vector<string> getExorInGroups() const {
            return exOrInGroups;
        }
        vector<float> getIzhCValues() const {
            return Izh_c_values;
        }
        vector<float> getIzhKValues() const {
            return Izh_k_values;
        }
        vector<float> getIzhVrValues() const {
            return Izh_Vr_values;
        }
        vector<float> getIzhVtValues() const {
            return Izh_Vt_values;
        }
        vector<float> getIzhAValues() const {
            return Izh_a_values;
        }
        vector<float> getIzhBValues() const {
            return Izh_b_values;
        }
        vector<float> getIzhVpeakValues() const {
            return Izh_Vpeak_values;
        }
        vector<float> getIzhVminValues() const {
            return Izh_Vmin_values;
        }
        vector<float> getIzhDValues() const {
            return Izh_d_values;
        }
        vector<string> getNeuronTypesValues() const {
            return neuron_types;
        }

        int getNumberOfConnections() const {
            return pre_synapse_neurons.size();
        }
        vector<int> getPreSynapseNeurons() const {
            return pre_synapse_neurons;
        }
        vector<int> getPostSynapseNeurons() const {
            return post_synapse_neurons;
        }
        vector<float> getGValues() const {
            return g_values;
        }
        vector<int> getDelays() const {
            return delays;
        }
        vector<float> getConnectionProbabilities() const {
            return conn_prob_values;
        }        
        vector<vector<float>> getConnectionRangeWeight() const {
            return conn_range_weight;
        }      
    

       
 private:
    // Data members to store sizes and neuron IDs
    vector<float> Input_currents;
    vector<int> Neuron_groups;
    vector<int> Population_Sizes;
    vector<int> stim_group_sizes;
    vector<int> stim_times;
    vector<float> background_currents;
    vector<string> exOrInGroups;
    vector<float> Izh_c_values;
    vector<float> Izh_k_values;
    vector<float> Izh_Vr_values;
    vector<float> Izh_Vt_values;
    vector<float> Izh_a_values;
    vector<float> Izh_b_values;
    vector<float> Izh_Vpeak_values;
    vector<float> Izh_Vmin_values;
    vector<float> Izh_d_values;
    vector<string> neuron_types;
    
    vector<int> pre_synapse_neurons;
    vector<int> post_synapse_neurons;
    vector<float> g_values;
    vector<int> delays;
    vector<float> conn_prob_values;
    vector<vector<float>> conn_range_weight;
    float connectionScale= 1.0;

    // Method to parse the config file
    void parseConfigFile(char* filePath) {
        ifstream file(filePath);
        string line;
    
        // Read the file line by line
        while (getline(file, line)) {
            
            // Ignore comments or empty lines
            if (line.empty() || line.find("//") == 0) {
                continue;
            }
            if (line.find("#### End of neurons") == 0){
                break;
            }
            //input current,background current, Neuron groupNo,Neuron Type,E/I,Population Size,stimGroupSize,stimTime,Izh C,Izh k,Izh Vr,Izh Vt,Izh a,Izh b,Izh Vpeak,Izh Vmin,Izh d
            int Neuron_groupNo, Population_Size, stim_group_size, stim_time;
            float input_current,background_current,Izh_c, Izh_k, Izh_Vr, Izh_Vt, Izh_a, Izh_b, Izh_Vpeak, Izh_Vmin, Izh_d;
            string neuron_type, e;

            istringstream ss(line);

            string token;
            getline(ss, token, ',');
            input_current = stof(token);
            getline(ss, token, ',');
            background_current = stof(token);
            getline(ss, token, ','); // Read first value as a string
            Neuron_groupNo = stoi(token);
            getline(ss, neuron_type,',');
            getline(ss, e, ',');
            getline(ss, token, ',');
            Population_Size = stoi(token);
            getline(ss, token, ',');
            stim_group_size = stoi(token);
            getline(ss, token, ',');
            stim_time = stoi(token);
            getline(ss, token, ',');
            Izh_c = stof(token);
            getline(ss, token, ',');
            Izh_k = stof(token);
            getline(ss, token, ',');
            Izh_Vr = stof(token);
            getline(ss, token, ',');
            Izh_Vt = stof(token);
            getline(ss, token, ',');
            Izh_a = stof(token);
            getline(ss, token, ',');
            Izh_b = stof(token);
            getline(ss, token, ',');
            Izh_Vpeak = stof(token);
            getline(ss, token, ',');
            Izh_Vmin = stof(token);
            getline(ss, token, ',');
            Izh_d= stof(token);           

            Input_currents.push_back(input_current);
            background_currents.push_back(background_current);
            Neuron_groups.push_back(Neuron_groupNo);
            neuron_types.push_back(neuron_type);
            Population_Sizes.push_back(Population_Size);
            stim_group_sizes.push_back(stim_group_size);
            stim_times.push_back(stim_time);
            exOrInGroups.push_back(e);
            Izh_c_values.push_back(Izh_c);
            Izh_k_values.push_back(Izh_k);
            Izh_Vr_values.push_back(Izh_Vr);
            Izh_Vt_values.push_back(Izh_Vt);
            Izh_a_values.push_back(Izh_a);
            Izh_b_values.push_back(Izh_b);
            Izh_Vpeak_values.push_back(Izh_Vpeak);
            Izh_Vmin_values.push_back(Izh_Vmin);
            Izh_d_values.push_back(Izh_d);
        }

        while (getline(file, line)) {
            // Ignore comments or empty lines
            if (line.empty() || line.find("//") == 0) {
                continue;
            }
            // Parse the line: /Presynaptic Neuron Type,Postsynaptic Neuron Type,g,Connection Probability
            int pre_neuron, post_neuron, delay;
            float g, conn_prob, range_low, range_med, range_high;
            char delimiter;
            vector<float> tmp_range_weight;
            istringstream ss(line);

            string token;
            getline(ss, token, ',');
            pre_neuron = stoi(token);
            getline(ss, token, ',');
            post_neuron = stoi(token); 
            getline(ss, token, ',');
            g = stof(token);    
            getline(ss, token, ',');
            delay = stoi(token);
            getline(ss, token, ',');
            conn_prob = stof(token);

            getline(ss, token, ',');
            range_low = stof(token);
            getline(ss, token, ',');
            range_med = stof(token);
            getline(ss, token, ',');
            range_high = stof(token);
            tmp_range_weight.push_back(range_low);
            tmp_range_weight.push_back(range_med);
            tmp_range_weight.push_back(range_high);

            pre_synapse_neurons.push_back(pre_neuron);
            post_synapse_neurons.push_back(post_neuron);
            g_values.push_back(g);
            delays.push_back(delay);
            conn_prob_values.push_back(conn_prob * connectionScale);
            conn_range_weight.push_back(tmp_range_weight);
        }
    }
};

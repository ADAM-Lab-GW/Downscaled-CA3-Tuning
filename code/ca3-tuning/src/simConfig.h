#pragma once
#include <stdlib.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include "config_parser.h"

struct SimConfig{
    bool isDebug;
    bool isCOBA;
    bool isWeightLoaded;
    int randSeed;
    int outputTotalClasses;
    int outputTestClass;
    float connectionScale;
    char* inputNeuronGroup;
    char* weightFilePath;
    char* inputFilePath;
    char* networkConfigFilePath;
    char* outputFilePath;
    ConfigParser* configParser;
};

void printSimConfig(SimConfig* simConfig){
    printf("isDebug : %s\n", simConfig->isDebug ? "TRUE" : "FALSE");
    printf("isCOBA : %s\n", simConfig->isCOBA ? "TRUE" : "FALSE");
    printf("isWeightLoaded : %s\n", simConfig->isWeightLoaded ? "TRUE" : "FALSE");
    printf("randSeed : %d\n", simConfig->randSeed);
    printf("outputTotalClasses : %d\n", simConfig->outputTotalClasses);
    printf("outputTestClass : %d\n", simConfig->outputTestClass);
    printf("connectionScale : %f\n", simConfig->connectionScale);
    printf("weightFilePath : %s\n", simConfig->weightFilePath);
    printf("inputFilePath : %s\n", simConfig->inputFilePath);
    printf("networkConfigFilePath : %s\n", simConfig->networkConfigFilePath);
    printf("outputFilePath : %s\n", simConfig->outputFilePath);
}

SimConfig* generateConfig(int argc, char* argv[]){
    SimConfig* simConfig = new SimConfig();
    simConfig->isDebug = false;
    simConfig->isCOBA = false;
    simConfig->isWeightLoaded = false;
    simConfig->randSeed = 10;
    simConfig->outputTotalClasses = -1;
    simConfig->outputTestClass = -1;
    simConfig->connectionScale = 1.0;
    simConfig->weightFilePath = NULL;
    simConfig->inputFilePath = NULL;
    simConfig->outputFilePath = NULL;
    simConfig->networkConfigFilePath = NULL;
    simConfig->configParser = NULL;


    char* arg;
    for(int i=1; i<argc; i++){
        arg = argv[i];

        switch(arg[0]){
            case '-':
                switch(arg[1]){
                    case 'h':
                    case 'H':
                        printf("NEURAL-NETWORK OPTIONS\n");
                        printf("\nrequired params:\n");
			            printf("-n <file>\tPass config file for network groups/sizes\n");
                        printf("-s <file>\tSet output file directory where output files will be saved. eg.: /data/full_scale\n");
                        printf("\noptinal params:\n");
                        printf("-d\tTurn on debug display output\n");
                        printf("-r <int>\tSet random number seed\n");
                        printf("-c <int>\tSet a scale number for the connection probabilities\n");              
                        printf("-w <file>\tPass a weight file to the simulation\n");
                        printf("-o <int0> <int1>\tSet output of network with\n");
                        printf("                \tint0 - number of output classes\n");
                        printf("                \tint1 - index of selected output (0-indexed)\n");
                        printf("-i <file>\tPass an input file of spike times\n");
                        exit(0);
                        break;

                    case 'd':
                    case 'D':
                        simConfig->isDebug = true;
                        break;
                    case 'c':
                    case 'C':
                        simConfig->isCOBA = true;
                        break;

 //need to be fixed // case 'c':
                    // case 'C':
                    //     i++;
                    //     if(i>=argc){
                    //         printf("ERROR: No value supplied\n");
                    //         exit(1);
                    //     }
                    //     simConfig->connectionScale = argv[i];
                    //     arg = argv[i];
                    //     simConfig->configParser->connectionScale = atof(arg);                        
                    //     break;    

                    case 'w':
                    case 'W':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No file path supplied\n");
                            exit(1);
                        }
                        simConfig->isWeightLoaded = true;
                        simConfig->weightFilePath = argv[i];
                        break;

                    case 'r':
                    case 'R':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No value supplied\n");
                            exit(1);
                        }
                        arg = argv[i];
                        simConfig->randSeed = atoi(arg);
                        break;

                    case 'o':
                    case 'O':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No value supplied\n");
                            exit(1);
                        }
                        arg = argv[i];
                        simConfig->outputTotalClasses = atoi(arg);
                        
                        i++;
                        if(i>=argc){
                            printf("ERROR: No value supplied\n");
                            exit(1);
                        }
                        arg = argv[i];
                        simConfig->outputTestClass = atoi(arg);
                        break;

                    case 'i':
                    case 'I':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No file path supplied\n");
                            exit(1);
                        }
                        simConfig->inputFilePath = argv[i];
                        break;

                    case 's':
                    case 'S':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No file path supplied\n");
                            exit(1);
                        }
                        simConfig->outputFilePath = argv[i];
                        break;
                    
                    case 'n':
                    case 'N':
                        i++;
                        if(i>=argc){
                            printf("ERROR: No file path supplied\n");
                            exit(1);
                        }
                        simConfig->networkConfigFilePath = argv[i];
                        simConfig->configParser = new ConfigParser(simConfig->networkConfigFilePath);
                        break;

                    default:
                        printf("ERROR: insufficent parameter information\n");
                        printf("see -h for additional information\n");
                        exit(1);
                        break;
                }
                break;
            
            default:
                printf("ERROR: insufficent parameter information\n");
                printf("see -h for additional information\n");
                exit(1);
                break;
        }
    }

    return simConfig;
}

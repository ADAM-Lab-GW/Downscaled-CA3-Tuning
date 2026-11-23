#!/bin/sh

# Check if the directory $DG_BUILD exists
if [ ! -d "$DG_BUILD" ]; then
  # Create the directory if it doesn't exist
  mkdir "$DG_BUILD"
  echo "Directory $DG_BUILD created."
else
  echo "Directory $DG_BUILD already exists."
fi

cd $DG_BUILD
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX=$CARLSIM6_SOURCE $DG_PROJ

# check if the cmake command was successful
if [ $? -eq 0 ]; then
    echo "CMake configuration successful. Starting the build."

    # Run the build command
    cmake --build ./

    # Check if the build was successful
    if [ $? -eq 0 ]; then
        echo "Build successful. Copying the executable."

        # Copy the executable to the desired directory
        cp $DG_BUILD/DG_simulation $DG_RUN
        
        # Optionally, check if the copy was successful
        if [ $? -eq 0 ]; then
            echo "Executable copied successfully."
        else
            echo "Failed to copy the executable."
        fi
    else
        echo "Build failed."
    fi
else
    echo "CMake configuration failed."
fi

project(DG_simulation)

set(CARLSIM6_INSTALL_DIR $ENV{HOME}/carlsim6)
include_directories(${CARLSIM6_INSTALL_DIR}/include)
link_directories(${CARLSIM6_INSTALL_DIR}/lib)

find_package(OpenMP REQUIRED)  # <— finds OpenMP
# Targets  
add_executable(DG_simulation
    src/main_DG_simulation.cpp
)

# definitions     
if(CARLSIM_NO_CUDA)
    target_compile_definitions(DG_simulation PUBLIC
        -D__NO_CUDA__ )
endif()

# Linking    
target_link_libraries(DG_simulation PRIVATE OpenMP::OpenMP_CXX
    carlsim
    carlsim-stopwatch
    PRIVATE OpenMP::OpenMP_CXX
)
target_include_directories(DG_simulation PRIVATE
    ../../tools/stopwatch
)
   
        
# Installation   
install(TARGETS DG_simulation
    EXPORT carlsim
    RUNTIME 
        DESTINATION $<$<CONFIG:Debug>:debug/>samples 
        COMPONENT DG_simulation
        )

#install(FILES DG_simulation DESTINATION $<$<CONFIG:Debug>:debug/>samples)          

cmake_minimum_required(VERSION 3.16.3...3.22.6 FATAL_ERROR)

project(SlicerMRIMetry)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/DrAndrey75/SlicerMRIMetry")
set(EXTENSION_CATEGORY "Quantification")
set(EXTENSION_CONTRIBUTORS "Andrey Zhilyakov (Ural State Medical University)")
set(EXTENSION_DESCRIPTION "Automated shoulder MRI morphometry from multi-class segmentations (shoulder_master_v3, labels 0..37): humeral head, glenoid version/inclination, subluxation, AHD, acromion reformat Bigliani/slope/curvature, LAA, CSA, Y-view, Zanetti, Thomazeau, Goutallier/GFDI, and volumes. Research use only.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/DrAndrey75/SlicerMRIMetry/main/SlicerMRIMetry.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/DrAndrey75/SlicerMRIMetry/main/Screenshots/mrimetry_module_phantom.png https://raw.githubusercontent.com/DrAndrey75/SlicerMRIMetry/main/Screenshots/mrimetry_landmarks_phantom_views.png")
set(EXTENSION_DEPENDS "NA")
set(EXTENSION_LICENSE "Apache-2.0")
set(EXTENSION_README_FILE ${CMAKE_CURRENT_SOURCE_DIR}/README.md)
set(EXTENSION_STATUS "Beta")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Shared library and configuration resources (scripted; installed next to modules)
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/MRIMetryLib
  DESTINATION ${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}
  FILES_MATCHING
    PATTERN "*.py"
    PATTERN "*.json"
    PATTERN "*.yaml"
    PATTERN "__pycache__" EXCLUDE
)
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/Resources
  DESTINATION ${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}/SlicerMRIMetryResources
)

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(MRIMetry)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})

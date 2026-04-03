# BENCHMARK: This program was used to generate the SMPL shape parameters (betas) of the subjects.

# Virtual Caliper - BodyCreator
+ https://virtualcaliper.is.tue.mpg.de
+ Perceiving Systems, Max Planck Institute for Intelligent Systems
  + https://ps.is.tuebingen.mpg.de/

Desktop application which allows to create body shapes based on body measurement input.

The calculated body values (SMPL beta values) can be exported and used in the Virtual Caliper BodyMeshExporter tool to generate FBX files.

# Usage
1. Select desired measurement regressor from top-left dropdown list
    + Inputs 2: Height, Weight
      + This is the easiest to manually adjust and we recommend to start with this
    + Inputs 4: Height, Weight, Armspan, Inseam height
    + Inputs 5: Height, Weight, Armspan, Inseam height, Inseam width
    + Inputs 6: Height, Weight, Armspan, Inseam height, Inseam width, Wrist-to-shoulder distance

2. Adjust measurements
   + Ensure that all the calculated 10 body beta values are within [-5, 5] for the desired target gender.

3. Click on Export button to export calculated body beta values for both genders to .json files in current working directory

4. Use the BodyMeshExporter tool to generate a skeletal .fbx mesh from the exported body beta values. The skeletal mesh can then be imported in game engines like Unity or Unreal Engine.
    + Note that it is also possible to generate the proper body shape at runtime by loading these values from disk and setting the proper blendshapes in the used game engine. Note that the joint positions then have to be recalculated. See Unity source project for details on how it is done in this tool.

# Notes
+ Calculating the weight will take several seconds and will block the UI during that time

+ macOS
  + Gatekeeper will prevent export of .json files when standalone macOS BodyCreator application was downloaded on local PC
    + Workaround: Launch application from Terminal with provided helper script: `./BodyCreator-macOS.sh`

+ Unity Project: FBX Mesh Import Settings
  + Mesh compression: Off
    + ensures no change of vertex indices
  + Read/Write enabled
  + Optimize mesh: off
    + ensures no change of vertex indices
  + Normals: Calculate
    + needed for automatic normal recalculation on blend shape changes

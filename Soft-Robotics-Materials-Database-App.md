<p align="center">
  <a href="https://soro-materials-database.herokuapp.com/"><img src="https://raw.githubusercontent.com/LucMarechal/Soft-Robotics-Materials-Database/master/assets/icon_SoRoDB_App.svg"></a>
</p>

# Fit experimental data and derive constitutive model parameters

## 1) Material selection
Choose the desired silicone rubber in the "Material" dropdown menu as shown in the image below (1). Here we select "Dragon Skin 30". The plot area on the right shows the respective experimental data for the chosen material. At this point you're able the download the raw experimental data, visit the vendor's website (2) and obtain detailed information on the experiment specifications (3).
![MaterialSelection](https://user-images.githubusercontent.com/12684124/98270989-5f02d800-1f87-11eb-9abd-2fe3dca5b667.png)

## 2) Model and data selection
In the next step, the desired constitutive model (4) and respective model order (5) are chosen. Here we selected a 3rd order Ogden formulation. The defined Principal True Cauchy Stress for the given model with the respective model parameters is indicated. Moreover, it is possible to let the application choose an appropriate model for you (6). In that case, all constitutive models are tested and the best fitting model is returned with its parameters. Finally the data can be converted from True Stress and Strain to Engineering Stress and Strain (7). Upon pressing the "Fit Data" button, the desired model parameters are derived and shown. The plot is updated with the model fit.

![ModelAndDataSelection](https://user-images.githubusercontent.com/12684124/98272316-de44db80-1f88-11eb-8208-3cb9125d2704.png)

## 3) Output and plot area
The fitted model parameters are indicated according to the defined formulation with the respective Akaike Information Criterion (AIC) (8). Experimental and fitted data are shown in the plot area. The minimum and maximum investigated strain can be adjusted to allow for model fitting in a subset of the overall range of the material (9). After the strain range is adjusted the model has to be refitted.

![PlotArea](https://user-images.githubusercontent.com/12684124/98274802-cae73f80-1f8b-11eb-85c8-773c64ad2b67.png)

<video src="https://user-images.githubusercontent.com/36209435/115527428-55e59900-a291-11eb-8298-0886f42c2df9.mp4" width="320" height="200" controls preload></video>
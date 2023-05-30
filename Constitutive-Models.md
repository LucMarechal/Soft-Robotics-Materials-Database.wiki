## Principal Cauchy stress constitutive models

Hyperelastic material models often rely upon the strain energy density function _**W**_ formulated in terms of strain invariants. Under the assumption of an isotropic incompressible behavior of the material under uniaxial loading, the principal Cauchy stress constitutive models as a function of invariants yields:

$\left(\lambda_{1}=\lambda , \lambda_{2} = \lambda_{3} = \lambda^{-1/2}\right)$

$W = C_{10}\left(I_{1}+3\right) + C_{01}\left(I_{2}-3\right)$

$W = W(I_{1},I_{2},I_{3})$

$I_{1}={\lambda_{1}}^{2} + {\lambda_{2}}^{2} + {\lambda_{3}}^{2}$

$I_{2}={\lambda_{1}}^{2}{\lambda_{2}}^{2} + {\lambda_{2}}^{2}{\lambda_{3}}^{2} + {\lambda_{1}}^{2}{\lambda_{3}}^{2}$

$I_{3}={\lambda_{1}}^{2}{\lambda_{2}}^{2}{\lambda_{3}}^{2}$


$\sigma_{\text{true uniax}} = 2 \left(\lambda^{2} -\dfrac{1}{\lambda}\right) \cdot \left(C_{10} + \dfrac{C_{01}}{\lambda}\right)$

$\sigma_{\text{true uniax}} = 2 \left(\lambda^{2} -\dfrac{1}{\lambda}\right) \cdot \left(\dfrac{\partial W}{\partial I_{1}} + \dfrac{1}{\lambda}\dfrac{\partial W}{\partial I_{2}}\right)$

$\sigma_{\text{eng uniax}} = 2 \left(\lambda -\dfrac{1}{\lambda^{2}}\right) \cdot \left(\dfrac{\partial W}{\partial I_{1}} + \dfrac{1}{\lambda}\dfrac{\partial W}{\partial I_{2}}\right)$

where, the Cauchy-Green invariants I<sub>1</sub> and I<sub>2</sub>, are in this particular case a function of the stretch lambda:

![equation](https://latex.codecogs.com/svg.latex?I_%7B1%7D%20%3D%20%5Clambda%5E%7B2%7D%20+%20%5Cdfrac%7B2%7D%7B%5Clambda%7D%20%24%2C%20%24I_%7B2%7D%20%3D%202%20%5Clambda%5E%7B2%7D%20+%20%5Cdfrac%7B1%7D%7B%5Clambda%5E%7B2%7D%7D%20%24%2C%20with%20%24%5Clambda%20%3D%20%5Cexp%28%5Cvarepsilon_%7B%5Ctext%7Btrue%20uniax%7D%7D%29)


## Ogden Model

### Strain energy density function

![equation](http://latex.codecogs.com/svg.latex?W%3D%5Csum%5Climits_%7Bp%3D1%7D%5E%7Bn%7D%7B%5Cfrac%7B%5Cmu_%7Bp%7D%7D%7B%5Calpha_%7Bp%7D%7D%7D%5Cleft%5B%5Clambda%20_%7B1%7D%5E%7B%5Calpha_%7Bp%7D%7D+%5Clambda_%7B2%7D%5E%7B%5Calpha_%7Bp%7D%7D+%5Clambda_%7B3%7D%5E%7B%5Calpha_%7Bp%7D%7D-3%5Cright%5D)

### Principal Cauchy stress

![equation](https://latex.codecogs.com/svg.latex?%5Csigma_%7Btrue%20%5C%20uniax%7D%3D%5Csum%5Climits_%7Bp%3D1%7D%5E%7Bn%7D2%5Cmu_%7Bp%7D%5Cleft%5B%5Clambda%5E%7B%28%5Calpha_%7Bp%7D-1%29%7D-%5Clambda%20%5E%7B-%28%5Cfrac%20%7B1%7D%7B2%7D%5Calpha%20_%7Bp%7D+1%29%7D%5Cright%5D)
<br/><br/> 
![equation](https://latex.codecogs.com/svg.latex?%5Csigma_%7Beng%20%5C%20uniax%7D%3D%5Csum%5Climits_%7Bp%3D1%7D%5E%7Bn%7D2%5Cmu_%7Bp%7D%5Cleft%5B%5Clambda%5E%7B%28%5Calpha_%7Bp%7D-2%29%7D-%5Clambda%20%5E%7B-%5Cfrac%20%7B1%7D%7B2%7D%5Calpha%20_%7Bp%7D%7D%5Cright%5D)

### Python implementation

```python

import numpy as np

class Hyperelastic:

    def __init__(self, model, parameters, order, data_type):
        self.model = model
        self.order = order
        self.parameters = parameters
        self.param_names = []
        self.data_type = data_type

        if model == 'Ogden':
            initialGuessMu = np.array([0.1]*self.order)
            initialGuessAlpha = np.array([0.2]*self.order)
            self.initialGuessParam = np.append(initialGuessMu,initialGuessAlpha)
            self.nbparam = self.order*2
            muVec_names = ["µ1","µ2","µ3"][0:self.order]
            alphaVec_names = ["α1","α2","α3"][0:self.order]
            self.param_names = np.append(muVec_names,alphaVec_names)

def OgdenModel(self, parameters, Strain):
    """Ogden hyperelastic model (incompressible material under uniaxial tension)"""

    # parameter is a 1D array : [mu0,mu1,...,mun,alpha0,alpha1,...,alphan] 
    muVec = parameters.reshape(2, self.order)[0]    # muVec is a 1D array : [mu0,mu1,...,mun]
    alphaVec = parameters.reshape(2, self.order)[1] # muVec is a 1D array : [alpha0,alpha1,...,alphan]

    if self.data_type == 'True':
        lambd = np.exp(Strain)   # lambd i.e lambda
    elif self.data_type == 'Engineering':
        lambd = 1 + Strain
    else:
        print("Data type error. Data is neither 'True' or 'Engineering'. ") 

    # broadcasting method to speed up computation
    lambd = lambd[np.newaxis, :]
    muVec = muVec[:self.order, np.newaxis]
    alphaVec = alphaVec[:self.order, np.newaxis]

    if self.data_type == 'True':
        Stress = np.sum(2*muVec*(lambd**(alphaVec - 1) - lambd**(-((1/2)*alphaVec + 1))), axis=0)
    elif self.data_type == 'Engineering':
        Stress = np.sum((2*muVec*(lambd**(alphaVec - 1) - lambd**(-((1/2)*alphaVec + 1)))/lambd), axis=0)

    return Stress
```

### Example
```python
import numpy as np
import matplotlib as plt
from Hyperelastic import Hyperelastic

# Hyperelastic object
hyperelastic = Hyperelastic('Ogden', np.array([0]), 3, 'True')  # Instantiate an Hyperalastic object : Ogden model of order 3 using True data type

model_param = np.array([0.354, -0.129, -0.226, 3.316,  3.278, 3.278])   # [mu1, mu2, mu3, alpha1, alpha2, alpha3]
trueStrain = linspace(0, 1.5, 50)
trueStress = hyperelastic.ConsitutiveModel(model_param, trueStrain)

plt.plot(trueStrain, trueStress, 'r')
plt.xlabel('True Strain')
plt.ylabel('True Stress (MPa)')
plt.grid('on')
plt.show() 
```

## Yeoh Model

### Strain energy density function

![equation](https://latex.codecogs.com/svg.latex?W%3D%202%5Cleft%28%5Clambda%20-%20%5Clambda%5E%7B-2%7D%5Cright%29%20%5Csum%5Climits_%7Bi%3D1%7D%5E%7Bn%7D%20i%20.%20C_%7Bi%7D%20%28I_%7B1%7D-3%29%5E%7Bi-1%7D)

### Principal Cauchy stress

![equation](https://latex.codecogs.com/svg.latex?%5Csigma_%7Btrue%5C%20uniax%7D%3D%202%5Cleft%28%5Clambda%5E%7B2%7D%20-%5Cdfrac%7B1%7D%7B%5Clambda%7D%5Cright%29%5Csum%5Climits_%7Bi%3D1%7D%5E%7Bn%7D%20i.C_%7Bi%7D%20%5Cleft%28I_%7B1%7D-3%5Cright%29%5E%7Bi-1%7D)
<br/><br/> 
![equation](https://latex.codecogs.com/svg.latex?%5Csigma_%7Beng%5C%20uniax%7D%3D%202%5Cleft%28%5Clambda%20-%5Cdfrac%7B1%7D%7B%5Clambda%5E%7B2%7D%7D%5Cright%29%5Csum%5Climits_%7Bi%3D1%7D%5E%7Bn%7D%20i.C_%7Bi%7D%20%5Cleft%28I_%7B1%7D-3%5Cright%29%5E%7Bi-1%7D)

### Python implementation
```python
def YeohModel(self, cVec, Strain):
    """Yeoh hyperelastic model (incompressible material under uniaxial tension)"""
    
    if self.data_type == 'True':
        lambd = np.exp(Strain)
    elif self.data_type == 'Engineering':
        lambd = 1 + Strain
    else:
        print("Data type error. Data is neither 'True' or 'Engineering'. ")

    I1 = lambd**2 + 2/lambd

    Stress = np.zeros((self.order,len(Strain)))

    for i in range (0,self.order):
        if self.data_type == 'True':
            Stress[i,:] = 2*(lambd**2 - 1/lambd)*(i+1)*cVec[i]*((I1-3)**(i)) # true
        elif self.data_type == 'Engineering':
            Stress[i,:] = (2*(lambd - 1/(lambd**2))*(i+1)*cVec[i]*(I1-3)**(i))/lambd # eng
        else:
            print("Data type error. Data is neither 'True' or 'Engineering'. ")

        Stress_sum = np.sum(Stress, axis=0)
    return Stress_sum
```

### Example
```python
import numpy as np
import matplotlib as plt
from Hyperelastic import Hyperelastic

# Hyperelastic object
hyperelastic = Hyperelastic('Yeoh', np.array([0]), 2, 'Engineering')  # Instantiate an Hyperalastic object : Yeoh model of order 2 using Engineering data type

model_param = np.array([3.278, 0.384])   # [C1, C2]
engStrain = linspace(0, 1.5, 50)
engStress = hyperelastic.ConsitutiveModel(model_param, engStrain)

plt.plot(engStrain, engStress, 'r')
plt.xlabel('Engineering Strain')
plt.ylabel('Engineering Stress (MPa)')
plt.grid('on')
plt.show() 
```

## Relevant references

_Martins PALS, Natal Jorge RM, Ferreira AJM. A Comparative Study of Several Material Models for Prediction of Hyperelastic Properties: Application to Silicone-Rubber and Soft Tissues. Strain. 2006;42(3):135–147._

_Rackl  M. Material testing and hyperelastic material model curve fitting for Ogden, Polynomial and Yeoh models. In: ScilabTEC (7th International Scilab Users Confer ence). Paris; 2015._

_Ogden RW, Saccomandi G, Sgura I. Fitting hyperelastic models to experimental data. Computational Mechanics. 2004 nov;34(6):484–502._

_Bergström J. Elasticity/Hyperelasticity. In: Mechanics of Solid Polymers: Theory and Computational Modeling. William Andrew Publishing; 2015. p.209–307._
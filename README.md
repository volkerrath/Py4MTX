# Py4MTX
# Python Tools for MT


This repository currently contains scripts useful for EM imaging, modelling, and inversion. The tools refer to the 3D magnetotelluric inversion codes ModEM (https://github.com/magnetotellurics/ModEM), FEMTIC (https://github.com/yoshiya-usui/femtic), and FEMTIC-DABIC (https://github.com/hsong-28/FEMTIC-DABIC). Please be aware that this repo is under active development, and currently in a process of reorganization and adding tools related to FEMTIC, and thus some of these tools are not in production state. This collection is made available under GNU public license V3. 

** Dependencies on mtpy have been removed from this toolbox.**

The repository contains the following subdirectories:


 - 	**py4mt/scripts** Contains scripts  for pre-processing, visualization, and preparing the inversion of
 	MT data. It has the following subdirs:

	+ **femtic** for working with FEMTIC, modification and visualization of FEMITC tetrahedral models; setup and postprocessing and visualization of MT ensembles [8, 9, 13, 14].

	+ **modem** for working with ModEM, modification and visualization of models; working with Jacobians and sensitivities; setup of MT various MT methods [1, 2].

	+ **joint**: prototypes for ADMM joint inversion [15]. This is currently early work in progress.

	+ **general** for processing and visualization of MT data on the EDI level; 1-D inversions including anisotropy [7].

	+ **special** scripts/modules related to certain geographical targets and data sets.


 -	**py4mt/modules**
 	Contains the modules called from the above scripts run for different tasks of MT interpretation.

-  **py4mt/data** 
 	Test data for various parts of Py4MTX.

-  **py4mt/share** 
 	icons etc used by some scripts 
 
- 	**modem** 
	Modified and original ModEM source code including corresponding Makefiles, useful for 
	Jacobian related output. We used compiler directives for the changes.

- 	**femtic** 
	Modified and original FEMTIC source code, including corresponding Makefiles, useful for 
	Jacobian related output. We used compiler directives for the changes.

- 	**environment** 
	Contains conda environment description files, and some useful helper files for working 
	within the conda environment.


Get your working copy via git from the command line:

_git clone https://github.com/volkerrath/Py4MTX/_

This version will run under Python 3.11+ (3.13 being the current development platform). To install it in a Linux environment (e.g. Ubuntu, SuSE), you need to do the following:

(1) Download the latest Anaconda or Miniconda version  (https://docs.conda.io/projects/conda/en/latest/user-guide/install/download.html), and install by running the downloaded bash script.  In order to make updates secure and avoid inconsistencies, copy .condarc to your home directory. As the Miniconda installer is not updated very frequently, it is useful to run the following within the Miniconda base environment:

_conda update conda_

_conda update --all_

Do this regularly to keep everything consistent!

(2) Create an appropriate conda environment (including the necessary prerequisites) from the files Py4MTX.yml or Py4MTX.txt found in the Py4MTX _environment_ directory by:

_conda env create -f Py4MTX.yml_

or:

_conda create --name Py4MTX --file Py4MTX.txt_

This will set up a Python 3.11 environment with all dependencies for aempy. Don't forget to update also Py4MTX regularly, using _conda update --name Py4MTX --all_! 


(3) Activate this environment by:

_conda activate Py4MTX_

(4) In order to reproduce the identical behavior of matplotlib, you should copy the included  _matplotlibrc_ file to the appropriate directory. Under Linux (Ubuntu), this should be : _$HOME/.config/matplotlib/matplotlibrc_. Pertinent changes should be made there, or have to be made within the scripts/modules using the _mpl.rcParams[name]=value_ mechanism. 

(6) Currently we have defined two environmental variable, _PY4MTX_ROOT_ and _PY4MTX_DATA_. These need to be set in your .bashrc file pointing to the place where Py4MTX is installed, and where you keep your MT data, respectively. 

Example: 

_export PY4MT_ROOT='${HOME}/Py4MT/'_
	
_export PY4MT_DATA='${HOME}/Py4MT/data/'_

Keeping to this scheme makes life much easier when different persons work on the tools. Never change the sources within the repository, as this may produce conflicts when updating! 
Please keep in mind that this is experimental software, and will contain errors. Use at your own risk! However, we will frequently update the repository correcting bugs, and (re)adding additional functionality.  

# $\texttt{ModEM}$: Jacobian-related functionalities including sensitivities

This repository now also contains $\texttt{python}$ tools for manipulating, processing, analysing Jacobians from 3-D magnetotelluric inversion, including 
randomized singular value decompositions (SVD), and other tools related to the Nullspace-Shuttle method [1, 2]. Currently, we have implemented the tools necessary
for using Jacobians generated by $\texttt{ModEM}$ [3, 4]. As of today, the routines for manipulating/sparsifying the full Jacobian, the SVD, and the calculation of sensitivity 
can be used.


**Adapting $\texttt{ModEM}$ for Jacobian output**

The Jacobian  of a data and parameter set is defined as 

```math
J_{ij} = \frac{\delta d_i}{\delta m_j}. 
```

Before being able to use it for further action, a  few steps are necessary. $\texttt{ModEM}$ seeks the MAP solution to the usual Bayesian inverse problem [5] defined by:

```math
\Theta  = {({\mathbf{g}}({\mathbf{p}}) - {\mathbf{d}})^T}{\mathbf{C}}_{d}^{-1}({\mathbf{g}}({\mathbf{p}}) - {\mathbf{d}}) + {({\mathbf{p}} - {{\mathbf{p}}_a})^T}{\mathbf{C}}_{p}^{-1}({\mathbf{p}} - {{\mathbf{p}}_a}) =
 \left\Vert {{\mathbf{C}}_{d}^{-1/2}({\mathbf{g}}({\mathbf{p}}) - {\mathbf{d}})}  \right\Vert_2^2 +  \left\Vert {{\mathbf{C}}_{p}^{-1/2}({\mathbf{p}} - {{\mathbf{p}}_a})}  \right\Vert_2^2
```


Transformig the parameter vector by
```math
{\mathbf{\tilde{p}}}={\mathbf{C}}_{m}^{-1/2} {({\mathbf{p}}-{\mathbf{p}_a})} ,
```
the data by

```math
{\mathbf{\tilde{d}}}={\mathbf{C}_{d}^{-1/2}} {\mathbf{d}},
```

leads to the further transformation

```math
{\mathbf{\tilde{g}}}({\mathbf{\tilde{p}}})={\mathbf{C}_{d}^{-1/2}} {\mathbf{g}} ({\mathbf{C}}_{m}^{1/2} {\mathbf{\tilde{p}}}).
```

From this we havethe simplified objective function

```math
\tilde{\Theta} ({\mathbf{\tilde{p},\tilde{d}}}) = { \left\Vert {{\mathbf{\tilde d - \tilde g(\tilde p)}}}  \right\Vert_2^2} + \lambda { \left\Vert {{\mathbf{\tilde p}}}  \right\Vert_2^2}.
```
The Jacobian used within $\texttt{ModEM}$ is also calculated in the transformed system:

```math
  {\mathbf{\tilde{J}}} = {\mathbf{C}}_{d}^{-1/2} {\mathbf{J}} {\mathbf{C}}_{m}^{1/2}
```
For this reason, some minor changes in the $\texttt{ModEM}$ source code were made. They do not touch the original functionality, as they are controlled by 
compiler directives. Activating the new code is done by adding $\texttt{-DJAC}$ to the $\texttt{FFLAGS}$ line in the corresponding 
$\texttt{Makefile}$. The adapted code can be found in the $\texttt{modem}$ subdirectory of the  $\texttt{Py4MTX}$ repository, and 
can be simply copied to the original $\texttt{f90}$ subdirectory in the original source code. 

The changes made in the souce code will only be relevant to the parts used  by the calculation and storage of the Jacobian. In addition to the 
binary file $\texttt{Model.jac}$ containing the physical-space Jacobian (the name is arbitrary), also an ASCII file $`\texttt{Model\_jac.dat}`$ is 
created, which contains data information in the correct sequence and units. 

**Preprocessing the Jacobian**

The generated Jacobians for realistic models  can be large (several tens of Gb). For this reason the first step in working with the Jacobians is
to put them into a format easier to handle by $\texttt{python}$, and, as many of the elements of these matrices are small, reduce their size. This
is done in the script $`\texttt{MT\_jac\_proc.py}`$ .

**Sensitivities**

The use of sensitivities (in a variety of flavours) is comparatively easy, but needs some clarification, as it does not really conform 
to the everyday use of the word. Sensitivities are derived from the final model Jacobian matrix, which often is available from the inversion algorithm 
itself. It needs to be kept in mind that this implies any conclusions drawn are valid in the domain of validity for the Taylor expansion involved only. 
This may be a grave disadvantage in highly non-linear settings, but we believe that it still can be usefull for fast characterization of uncertainty.

Here, the parameter vector $\mathbf{m}$ is the natural logarithm of resistivity. This Jacobian is first normalized with the data error 
to obtain $\mathbf{\tilde{J}}$. While this procedure is uncontroversial, the definition of sensitivity is not unique, and various forms
an be found in the literature. 

$\texttt{Py4MTX}$ calculates "Euclidean" sensitivities, which are the most commonly used form. They are is defined as: 

$S^2_j = \sum_{i=1,n_d} \left|\tilde{J}_{ij}\right|^2=diag\left(\mathbf{\tilde{J}}^T\mathbf{\tilde{J}}\right)$.

The square root of this sensitivity is often preferred, and is implemented in many popular inversion codes. Also available
is coverage, where the absolute values of the Jacobian are summed: 

$\sum_{i=1,n_d} \left|\tilde{J}_{ij}\right|$

For a definition of a depth of investigation (DoI), or model blanking/shading, both forms can be used. 

When moving from the error-normalised Jacobian, $\mathbf{J}_d$ to sensitivity, there are more choices for further normalisation, depending 
on the understanding and use of this parameter. All mentioned sensitivities are dependent on the underlying mesh. If sensitivity is to be interpreted 
as an approximation to a continuous field over the volume of the model, it seems useful normalize by the cell volume. On the other hand, the effect of 
the volume and its geometry is important when investigating the true role of this cell in the inversion. Given that the raw sensitivities for 
different data types may vary 1-2 orders of magnitude), for some purposes (e.g., comparison of different data (sub)sets or definition of depths of 
investigation) it may be convenient to do a final normalization by the maximum value in the model. All these options are implemented in the $\texttt{Py4MTX}$ toolbox. 

# Ensemble methods for uncertainty quantification

Below you see first results for our newly implemented ensemble method for 3-D magnetotelluric inversions (FEMTIC-based). This follows the general approach formulated
by [14]. The example is for a survey of the Misti volcano (Southern Peru) published by Romero-Beltran et al. (2026) [16] 

<p align="center">
  <img src="images/misti_rnd.png"
       alt="Model result"
       width="1000">
  <br>
  <em>Misti inversion results (a) with associated ensemble spreads (b). These results were obtained from an approach similar to the geostatistical perturbation proposed in [14],
	  in this case with randomly placed pilot points. The first six maps are horizontal slides at various depths, the last two are orthogonal vertical slices through the Misti summit.
	  Note that two main reasons exist for low ensemble spreads: (1) resistivity structure is well determined ("resolved") by the data, (2) there is no sensitivity at all. We are currently
	  working on a remedy/mitigation for this problematic,  shared by all  ensemble methods of this type. 
  </em>
</p>

# Note: AI generated scripts

Since summer 2025 we have experimented with AI tools such as OpenAI's ChatGPT and Anthropic's Claude when implementing further scripts/modules. This approach turned out to be very 
useful and efficient, though requiring careful formulations of tasks, thorough checks and tests. Many preexisting pieces of code were cleaned, documented, and sometimes reorganized by 
Claude. In particular, the included README files were generated this way. A note concerning AI (co)authorship has been added to the doc strings and README files. 
 

# References

_[1] M. Deal, G. Nolet (1996) “Nullspace shuttles", Geophysical Journal International, 124, 372–380,doi:10.1111/j.1365-246X.1996.tb07027.x_

_[2] G. Muñoz, V. Rath (2006) “Beyond smooth inversion: the use of nullspace projection for the exploration of non-uniqueness in MT", Geophysical Journal International, 164, 301–311, 2006, doi:10.1111/j.1365-246X.2005.02825.x_

_[3] G. D. Egbert, A. Kelbert (2012) “Computational recipes for electromagnetic inverse problems”, Geophysical Journal International, 189, 251–267, doi:10.1111/j.1365-246X.2011.05347.x_

_[4] A. Kelbert, N. Meqbel, G. D. Egbert, K. Tandon (2014) “ModEM: A Modular System for Inversion of Electromagnetic Geophysical Data”, Computers & Geosciences, 66, 440–53, doi:10.1016/j.cageo.2014.01.010_

_[5] A. Tarantola (2005) "Inverse Problem Theory and Methods for Model Parameter Estimation", SIAM, Philadelphia PA, USA_
     
_[6] K. Schwalenberg, V. Rath, V. Haak (2002) “Sensitivity studies applied to a two-dimensional resistivity model from the Central Andes”, Geophysical Journal International, 150, doi:10.1046/j.1365-246X.2002.01734.x_
  
_[7] J. Pek, F.A.M Santos (2002) "Magnetotelluric impedances and parametric sensitivities for 1-D anisotropic layered media", Comput Geosci, 28, doi:10.1016/S0098-3004(02)00014-6_
  
_[8] D. Blatter, M. Morzfeld, K. Key, S. Constable (2022) "Uncertainty quantification for regularized inversion of electromagnetic geophysical data – Part I: motivation and theory", Geophysical Journal International, 231, 1057–1074. doi:10.1093/gji/ggac241_

_[9] D. Blatter, M. Morzfeld, K. Key, S. Constable (2022) "Uncertainty quantification for regularized inversion of electromagnetic geophysical data – Part II: application in 1-D and 2-D problems", Geophysical Journal International, 231, 1075–1095. doi:10.1093/gji/ggac242_

_[10] H. Song, P. Yu, Y. Usui, M. Uyeshima, D. Diba, L. Zhang (2025) "Three-dimensional Magnetotelluric Inversion based on a Data Space variant of Akaike’s Bayesian Information Criterion", Geophysics, doi:10.1190/geo-2025-0233_

_[11] W. Kong, H. Tan, C. Lin, M. Unsworth, B. Lee, M. Peng, M. Wang, M., T. Tong (2021) "Three-dimensional inversion of magnetotelluric data for a resistivity model with arbitrary anisotropy", Journal of Geophysical Research: Solid Earth, doi:10.1029/2020JB020562_
 
_[12] P. J. Green (1995) "Reversible Jump MCMC Computation and Bayesian Model determination", Biometrika, 82(4), 711–732, doi:10.1093/biomet/82.4.711_

_[13] E. Causse (2023) "Ensemble Scenario-Based Inversion: A New Approach for Estimating the Uncertainty of Resistivity Models Derived from 3D Controlled-Source Electromagnetic Data", Geophysical Prospecting, 71, 847–875, doi:10.1111/1365-2478.13351_

_[14] A. Suzuki (2026) "Assessing inversion uncertainty from initial-model variability in 3-D magnetotelluric inversion: Application to a geothermal field", Journal of Applied Geophysics, 251, 106320, doi:10.1016/j.jappgeo.2026.106320_

_[15] S. Boyd, L. Vandenberghe (2004) "Convex Optimization", Cambridge University Press._ 

_[16] G. Romero-Beltran, S. Byrdina, M. Unsworth, Y. Antayhua, H. Tavera, M. Ortega, J.L. Torres, V. Rath, M. Rivera, J. Ledo, D. Ramos, B. Ccallata, R. Ccacyancco (2026) "Magnetotelluric images of the hydrothermal and magmatic system beneath Volcan Misti (Peru)", Journal of Volcanology and Geothermal Research, 475, doi:10.1016/j.jvolgeores.2026.108625_
 
_[17] Riba-Pereyra, C., S. Byrdina,  A. Martí, C. Castro, J. Charroy, W. Kong, V. Rath, A. Junge, L. Metral, J.-L. Got (2026). Addressing anthropogenic noise and electrical anisotropy hints in magnetotelluric data from the Annecy area (French Pre-Alps). Earth, Planets and Space, 78, 195. doi:10.1186/s40623-026-02523-7_
 

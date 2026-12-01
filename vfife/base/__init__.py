"""The bottom layer: what every other layer uses and that uses nothing of
vfife's: the errors a caller sees (`errors`), the degrees of freedom
(`dof`), finite rotations (`rotations`), the assembly of element vectors
(`scatter`), and the stress and strain notations (`voigt`, `tensor`).
Elements, materials and kernels import from here, so no lower layer reaches
up. The module paths under `core` and the top of the package still work
(each is this one).
"""

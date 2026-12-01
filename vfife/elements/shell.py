"""Four-node flat Mindlin--Reissner shell reference kernel.

Two formulations of the same 24x24 local stiffness (the co-rotational
framework, the solvers and the numba and warp kernels take only that matrix
and the centroid resultant operator, so the formulation is chosen here and
nowhere else):

* `mitc4` (the default): bending 2x2; transverse shear by Dvorkin and
  Bathe's MITC4 (the covariant shear strains tied at the four edge
  midpoints), so no hourglass term; membrane 2x2 enhanced by Simo and
  Rifai's four assumed-strain modes (EAS), condensed in the element; the
  drilling penalty of Hughes and Brezzi at one point, stabilised by a small
  share of the full integration.
* `selective`: 2x2 for membrane and bending, one-point shear with an
  energy-scaled hourglass term, the drilling penalty 2x2. Its hourglass term
  stiffens bending with the element's aspect ratio and its shear locks on
  distorted thin meshes.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Shell4Data:
    frame: np.ndarray
    centroid: np.ndarray
    local_nodes: np.ndarray
    stiffness: np.ndarray
    area: float
    membrane: np.ndarray
    bending: np.ndarray
    shear: np.ndarray
    #: the centroid resultants [N(3); M(3); Q(2)] from the local deformation (8, 24)
    resultant: np.ndarray = None
    #: each corner's distance from the mean plane in the reference (4,): zero on a flat face
    offplane: np.ndarray = None


_SIGNS = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])


def shape(xi, eta):
    N=.25*(1+_SIGNS[:,0]*xi)*(1+_SIGNS[:,1]*eta)
    d=np.empty((2,4))
    d[0]=.25*_SIGNS[:,0]*(1+_SIGNS[:,1]*eta)
    d[1]=.25*_SIGNS[:,1]*(1+_SIGNS[:,0]*xi)
    return N,d


def frame(nodes, warpage_tolerance=0.05):
    x=np.asarray(nodes,float); c=x.mean(axis=0)
    ex=(x[1]-x[0])+(x[2]-x[3]); nx=np.linalg.norm(ex)
    normal=np.cross(x[2]-x[0],x[3]-x[1]); nn=np.linalg.norm(normal)
    if nx<=1e-14 or nn<=1e-14: raise ValueError("shell4 has a degenerate midsurface")
    ex/=nx; ez=normal/nn; ey=np.cross(ez,ex); ey/=np.linalg.norm(ey)
    R=np.vstack((ex,ey,ez)); local=(R@(x-c).T).T
    span=max(np.ptp(local[:,0]),np.ptp(local[:,1]),1e-30)
    if np.ptp(local[:,2])>float(warpage_tolerance)*span:
        raise ValueError("shell4 reference face is too warped; refine the surface mesh")
    local[:,2]=0.0
    return R,c,local


def _matrices(xy,E,nu,t,kappa,drilling_factor,hourglass_coeff):
    C=E/(1-nu*nu)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    Dm=t*C; Db=t**3*C/12; G=E/(2*(1+nu)); Ds=kappa*G*t*np.eye(2)
    K=np.zeros((24,24)); shear_full=np.zeros((24,24)); area=0.0
    gp=1/np.sqrt(3)
    for xi in (-gp,gp):
        for eta in (-gp,gp):
            N,dn=shape(xi,eta); J=dn@xy[:,:2]; det=np.linalg.det(J)
            if det<=1e-14: raise ValueError("shell4 has a non-positive in-plane Jacobian")
            dxy=np.linalg.solve(J,dn); Bm=np.zeros((3,24)); Bb=np.zeros((3,24)); Bd=np.zeros((1,24))
            for a in range(4):
                i=6*a; dx,dy=dxy[:,a]
                Bm[:,i:i+2]=[[dx,0],[0,dy],[dy,dx]]
                Bb[:,i+3:i+5]=[[0,dx],[-dy,0],[-dx,dy]]
                # rz equals the continuum spin 0.5*(dv/dx-du/dy).
                Bd[0,i]=.5*dy; Bd[0,i+1]=-.5*dx; Bd[0,i+5]=N[a]
            Bs_full=np.zeros((2,24))
            for a in range(4):
                i=6*a; dx,dy=dxy[:,a]
                Bs_full[:,i:i+6]=[[0,0,dx,0,N[a],0],[0,0,dy,-N[a],0,0]]
            K+=(Bm.T@Dm@Bm+Bb.T@Db@Bb+drilling_factor*G*t*(Bd.T@Bd))*det
            shear_full+=Bs_full.T@Ds@Bs_full*det
            area+=det
    N,dn=shape(0,0); J=dn@xy[:,:2]; det=np.linalg.det(J); dxy=np.linalg.solve(J,dn)
    Bs=np.zeros((2,24))
    for a in range(4):
        i=6*a; dx,dy=dxy[:,a]
        Bs[:,i:i+6]=[[0,0,dx,0,N[a],0],[0,0,dy,-N[a],0,0]]
    shear_reduced=Bs.T@Ds@Bs*(4*det)
    # Stabilised selective integration: only the full-minus-reduced shear
    # modes are added, scaled by t²/A.  Their stiffness is therefore O(E t³)
    # like bending, eliminating zero-energy modes without reintroducing the
    # O(E t) thin-shell shear locking of ordinary full integration.
    scale=hourglass_coeff*min(1.0,t*t/max(area,1e-30))
    K+=shear_reduced+scale*(shear_full-shear_reduced)
    return .5*(K+K.T),area,Dm,Db,Ds


def _membrane_bending_rows(N, dxy):
    """(Bm, Bb, Bd) at a point: membrane strains [exx, eyy, gxy], curvatures
    [kxx, kyy, kxy] and the drilling residual rz - (dv/dx - du/dy)/2."""
    Bm=np.zeros((3,24)); Bb=np.zeros((3,24)); Bd=np.zeros((1,24))
    for a in range(4):
        i=6*a; dx,dy=dxy[:,a]
        Bm[:,i:i+2]=[[dx,0],[0,dy],[dy,dx]]
        Bb[:,i+3:i+5]=[[0,dx],[-dy,0],[-dx,dy]]
        Bd[0,i]=.5*dy; Bd[0,i+1]=-.5*dx; Bd[0,i+5]=N[a]
    return Bm,Bb,Bd


def _covariant_shear(xy, xi, eta):
    """The covariant transverse shear strains (g_xi, g_eta) at a point, as
    rows over the 24 local dofs: g_xi = w,xi + x,xi*bx + y,xi*by with
    bx = ry, by = -rx (and likewise for eta)."""
    N,dn=shape(xi,eta); J=dn@xy
    G=np.zeros((2,24))
    for a in range(4):
        i=6*a
        for r in range(2):
            G[r,i+2]=dn[r,a]
            G[r,i+3]=-N[a]*J[r,1]
            G[r,i+4]=N[a]*J[r,0]
    return G


def _mitc4_shear(xy, xi, eta, tied):
    """MITC4 (Dvorkin and Bathe 1984): g_xi tied at A (0,-1) and C (0,1),
    g_eta at D (-1,0) and B (1,0), interpolated linearly across, and turned
    to Cartesian [gxz, gyz] with the point's Jacobian."""
    A,C,D,B=tied
    g=np.vstack((.5*(1-eta)*A[0]+.5*(1+eta)*C[0], .5*(1-xi)*D[1]+.5*(1+xi)*B[1]))
    _N,dn=shape(xi,eta); J=dn@xy
    return np.linalg.solve(J,g)


#: the share of the fully integrated drilling penalty added to the one-point
#: one (Hughes and Brezzi's), so the rotations about the normal have no
#: zero-energy pattern. ASDShellQ4 takes 0.01; here that stiffened a
#: cantilever in in-plane bending by 3% (0.970 of the beam's deflection on
#: MacNeal and Harder's six rectangles), 1e-3 by 1% (0.991), and the softest
#: non-rigid mode of a distorted element is still 7e-6 of its stiffest
DRILLING_STAB=1.0e-3


def _matrices_mitc4(xy,E,nu,t,kappa,drilling_factor,drilling_stab=DRILLING_STAB):
    """The MITC4 local stiffness and the centroid resultant operator."""
    C=E/(1-nu*nu)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    Dm=t*C; Db=t**3*C/12; G=E/(2*(1+nu)); Ds=kappa*G*t*np.eye(2)
    tied=[_covariant_shear(xy,0.,-1.),_covariant_shear(xy,0.,1.),
          _covariant_shear(xy,-1.,0.),_covariant_shear(xy,1.,0.)]
    _N0,dn0=shape(0,0); J0=dn0@xy; j0=np.linalg.det(J0)
    if j0<=1e-14: raise ValueError("shell4 has a non-positive in-plane Jacobian")
    # Simo and Rifai's enhanced membrane strains: E(xi, eta) are covariant
    # (natural) components, turned to Cartesian by the centroid's Jacobian
    # (eps_nat = T0 eps, so eps = T0^-1 eps_nat) and scaled by j0/j, so that
    # they integrate to zero (the constant-strain patch test holds). Turned
    # with T0^-T instead, a 45-degree parallelogram cantilever in in-plane
    # bending gave 0.11 of the beam's deflection; with T0^-1 it gives 0.58
    # (the incompatible modes of QM6 give 0.62 in MacNeal and Harder's table)
    T0=np.array([[J0[0,0]**2,J0[0,1]**2,J0[0,0]*J0[0,1]],
                 [J0[1,0]**2,J0[1,1]**2,J0[1,0]*J0[1,1]],
                 [2*J0[0,0]*J0[1,0],2*J0[0,1]*J0[1,1],J0[0,0]*J0[1,1]+J0[0,1]*J0[1,0]]])
    T0inv=np.linalg.inv(T0)
    K=np.zeros((24,24)); Kaa=np.zeros((4,4)); Kau=np.zeros((4,24))
    Kd_full=np.zeros((24,24)); area=0.0
    gp=1/np.sqrt(3)
    for xi in (-gp,gp):
        for eta in (-gp,gp):
            N,dn=shape(xi,eta); J=dn@xy; det=np.linalg.det(J)
            if det<=1e-14: raise ValueError("shell4 has a non-positive in-plane Jacobian")
            dxy=np.linalg.solve(J,dn)
            Bm,Bb,Bd=_membrane_bending_rows(N,dxy)
            Bs=_mitc4_shear(xy,xi,eta,tied)
            Ge=(j0/det)*T0inv@np.array([[xi,0,0,0],[0,eta,0,0],[0,0,xi,eta]])
            K+=(Bm.T@Dm@Bm+Bb.T@Db@Bb+Bs.T@Ds@Bs)*det
            Kaa+=Ge.T@Dm@Ge*det; Kau+=Ge.T@Dm@Bm*det
            Kd_full+=Bd.T@Bd*det
            area+=det
    K-=Kau.T@np.linalg.solve(Kaa,Kau)
    # Hughes and Brezzi's drilling penalty at the centroid, with a small
    # share of the full integration so the rotations about the normal have
    # no zero-energy pattern of their own
    N0,_=shape(0,0); dxy0=np.linalg.solve(J0,dn0)
    Bm0,Bb0,Bd0=_membrane_bending_rows(N0,dxy0)
    Kd_one=Bd0.T@Bd0*area
    K+=drilling_factor*G*t*((1.0-drilling_stab)*Kd_one+drilling_stab*Kd_full)
    # the centroid's resultants: the enhanced strains vanish there (E(0,0) = 0)
    Bs0=_mitc4_shear(xy,0.,0.,tied)
    res=np.vstack((Dm@Bm0,Db@Bb0,Ds@Bs0))
    return .5*(K+K.T),area,Dm,Db,Ds,res


def _resultant_selective(xy,Dm,Db,Ds):
    N,dn=shape(0,0); J=dn@xy; dxy=np.linalg.solve(J,dn)
    Bm,Bb,_Bd=_membrane_bending_rows(N,dxy); Bs=np.zeros((2,24))
    for a in range(4):
        i=6*a; dx,dy=dxy[:,a]
        Bs[:,i:i+6]=[[0,0,dx,0,N[a],0],[0,0,dy,-N[a],0,0]]
    return np.vstack((Dm@Bm,Db@Bb,Ds@Bs))


#: the shell4 formulations (`element.formulation`)
FORMULATIONS=("mitc4","selective")


def precompute(nodes,E,nu,thickness,kappa=5/6,drilling_factor=1.0,
               hourglass_coeff=0.1,warpage_tolerance=0.05,formulation="selective",offset=0.0):
    E=float(E); nu=float(nu); t=float(thickness)
    if E<=0 or not -1<nu<.5 or t<=0: raise ValueError("shell4 needs E>0, -1<nu<0.5 and thickness>0")
    if kappa<=0 or drilling_factor<=0 or hourglass_coeff<0:
        raise ValueError("shell4 kappa/drilling_factor must be positive and hourglass_coeff non-negative")
    if formulation not in FORMULATIONS:
        raise ValueError(f"shell4 formulation is one of {', '.join(FORMULATIONS)}, not {formulation!r}")
    R,c,local=frame(nodes,warpage_tolerance)
    xy=local[:,:2]
    if formulation=="mitc4":
        K,A,Dm,Db,Ds,res=_matrices_mitc4(xy,E,nu,t,kappa,drilling_factor)
        # A warped face (Taylor's correction): the element is flat, on the
        # mean plane, and its corners are off it by z. Each corner drives
        # the point of the plane below it as a rigid arm would --
        # u_p = u + theta x (-z e3) -- so a force at the corner has its lever.
        # Without it MacNeal and Harder's twisted beam (12 x 2, 90 degrees)
        # deflected 0.42 and 0.56 of the reference; with it 1.00 and 1.00.
        # A flat face has z = 0 and the matrix is unchanged.
        z=(R@(np.asarray(nodes,float)-c).T).T[:,2]
        # An offset plate (a frame model's plates): its mid-surface is
        # `offset` above the nodes along the normal, driven by the same arms:
        # the corner's height off the plate is z - offset
        zp=z-float(offset)
        if np.any(zp!=0.0):
            W=np.eye(24)
            for a in range(4):
                i=6*a; W[i,i+4]=-zp[a]; W[i+1,i+3]=zp[a]
            K=W.T@K@W; res=res@W
    else:
        if offset:
            raise ValueError("shell4 offset is the MITC4 plate's; the selective element has none")
        K,A,Dm,Db,Ds=_matrices(local,E,nu,t,kappa,drilling_factor,hourglass_coeff)
        res=_resultant_selective(xy,Dm,Db,Ds)
        z=np.zeros(4)
    return Shell4Data(R,c,local,K,A,Dm,Db,Ds,res,z)


def resultants(data, local_q):
    if data.resultant is not None:
        return data.resultant@local_q
    return _resultant_selective(data.local_nodes[:,:2],data.membrane,data.bending,data.shear)@local_q

# --------------------------------------------------------------------------- #
#  shell3 -- 3-node flat Mindlin--Reissner (constant strain triangle)
# --------------------------------------------------------------------------- #

@dataclass
class Shell3Data:
    frame: np.ndarray
    centroid: np.ndarray
    local_nodes: np.ndarray
    stiffness: np.ndarray
    area: float
    membrane: np.ndarray
    bending: np.ndarray
    shear: np.ndarray

def shape_tri(xi, eta):
    N=np.array([1-xi-eta, xi, eta], dtype=float)
    d=np.array([[-1.,1.,0.],[-1.,0.,1.]])
    return N,d

def frame_tri(nodes, warpage_tolerance=0.05):
    x=np.asarray(nodes,float); c=x.mean(axis=0)
    ex=x[1]-x[0]; nx=np.linalg.norm(ex)
    normal=np.cross(x[1]-x[0], x[2]-x[0]); nn=np.linalg.norm(normal)
    if nx<=1e-14 or nn<=1e-14: raise ValueError("shell3 has a degenerate midsurface")
    ex/=nx; ez=normal/nn; ey=np.cross(ez,ex); ey/=np.linalg.norm(ey)
    R=np.vstack((ex,ey,ez)); local=(R@(x-c).T).T
    local[:,2]=0.0
    return R,c,local

def _matrices_tri(xy,E,nu,t,kappa,drilling_factor):
    C=E/(1-nu*nu)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    Dm=t*C; Db=t**3*C/12; G=E/(2*(1+nu)); Ds=kappa*G*t*np.eye(2)
    N,d = shape_tri(1/3,1/3)
    J=d@xy[:,:2]; det=np.linalg.det(J)
    if det<=1e-14: raise ValueError("shell3 has a non-positive in-plane Jacobian")
    dxy=np.linalg.solve(J,d); area=0.5*det
    K=np.zeros((18,18))
    Bm=np.zeros((3,18)); Bb=np.zeros((3,18)); Bd=np.zeros((1,18))
    for a in range(3):
        i=6*a; dx,dy=dxy[:,a]
        Bm[:,i:i+2]=[[dx,0],[0,dy],[dy,dx]]
        Bb[:,i+3:i+5]=[[0,dx],[-dy,0],[-dx,dy]]
        Bd[0,i]=.5*dy; Bd[0,i+1]=-.5*dx; Bd[0,i+5]=N[a]
    Bs=np.zeros((2,18))
    for a in range(3):
        i=6*a; dx,dy=dxy[:,a]
        Bs[:,i:i+6]=[[0,0,dx,0,N[a],0],[0,0,dy,-N[a],0,0]]
    K=(Bm.T@Dm@Bm+Bb.T@Db@Bb+drilling_factor*G*t*(Bd.T@Bd)+Bs.T@Ds@Bs)*det*0.5
    # det*0.5 == area, already included as factor ; keep as area scaling
    return 0.5*(K+K.T),area,Dm,Db,Ds

def precompute_tri(nodes,E,nu,thickness,kappa=5/6,drilling_factor=1.0,warpage_tolerance=0.05):
    E=float(E); nu=float(nu); t=float(thickness)
    if E<=0 or not -1<nu<.5 or t<=0: raise ValueError("shell3 needs E>0, -1<nu<0.5 and thickness>0")
    if kappa<=0 or drilling_factor<=0: raise ValueError("shell3 kappa/drilling must be positive")
    R,c,local=frame_tri(nodes,warpage_tolerance)
    K,A,Dm,Db,Ds=_matrices_tri(local,E,nu,t,kappa,drilling_factor)
    return Shell3Data(R,c,local,K,A,Dm,Db,Ds)

def resultants_tri(data, local_q):
    N,d=shape_tri(1/3,1/3); J=d@data.local_nodes[:,:2]; dxy=np.linalg.solve(J,d)
    Bm=np.zeros((3,18)); Bb=np.zeros((3,18)); Bs=np.zeros((2,18))
    for a in range(3):
        i=6*a; dx,dy=dxy[:,a]
        Bm[:,i:i+2]=[[dx,0],[0,dy],[dy,dx]]
        Bb[:,i+3:i+5]=[[0,dx],[-dy,0],[-dx,dy]]
        Bs[:,i:i+6]=[[0,0,dx,0,N[a],0],[0,0,dy,-N[a],0,0]]
    return np.concatenate((data.membrane@(Bm@local_q),data.bending@(Bb@local_q),data.shear@(Bs@local_q)))

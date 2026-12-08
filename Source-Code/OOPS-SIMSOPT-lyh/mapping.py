import logging
from typing import Union, Iterable

import numpy as np

logger = logging.getLogger(__name__)

try:
    from mpi4py import MPI
except ImportError as e:
    MPI = None
    logger.debug(str(e))

try:
    import booz_xform
except ImportError as e:
    booz_xform = None
    logger.debug(str(e))

from simsopt.mhd.vmec import Vmec
from simsopt.mhd import Boozer
from simsopt._core.optimizable import Optimizable,make_optimizable
from simsopt._core.types import RealArray
from simsopt._core.descriptor import Integer

from scipy.interpolate import UnivariateSpline
from scipy.interpolate import interp1d
from scipy.integrate   import quad

import matplotlib.pyplot as plt

__all__ = [
    'OmnigenityLineTransWithNfp',
    'MattMappingOmnigenity',
    'PaperMappingOmnigenity',
    'OOPSMappingOmnigenity',
    'LCFormMappingOmnigenity',
    'MirrorRatioPen',
]

class OmnigenityLineTransWithNfp:
    '''
    Matt Map in (73)
    With Nfp transform
    '''
    def __init__(self,s,D,iota,Nfp,M,N):
        self.s = s
        self.D = D
        self.iota = 1/iota if N == 0 else iota/((N-iota*M)*Nfp)
        self.Nfp = Nfp
        self.M = M
        self.N = N

    def lowpi_equation(self,eta,theta):
        return    np.pi \
                - self.s(eta,theta+self.iota*self.D(eta)) \
                - self.D(eta)
    
    def uppi_equation(self,eta,theta):
        return    np.pi \
                + self.s(2*np.pi-eta, -theta+self.iota*self.D(2*np.pi-eta)) \
                + self.D(2*np.pi-eta)
    
        
    def eta_to_zeta_transfor(self,eta,theta):
        index_pi = np.where(eta < np.pi)[0][-1]
        eta_lower = eta[:index_pi+1]
        eta_upper = eta[index_pi+1:]

        el2,theta2 = np.meshgrid(eta_lower,theta)
        zeta_lower = self.lowpi_equation(el2,theta2)
        eu2,theta2 = np.meshgrid(eta_upper,theta)
        zeta_upper = self.uppi_equation(eu2,theta2)

        zeta = np.append(zeta_lower,zeta_upper,axis=1)
        return zeta

class MattMappingOmnigenity(Optimizable):
    """
    This class using Matt Landreman Mapping to construct Omnigentiy on
    a given flux surface based on the Boozer spectrum.

    Args:
        boozer: A Boozer object on which the calculation will be based.
        s: The normalized toroidal magnetic flux for the flux surface to analyze. Should be in the range [0, 1].
        helicity_m: The poloidal mode number of the symmetry you want to achive.
           The departure from symmetry ``B(helicity_m * theta - nfp * helicity_n * zeta)`` will be reported.
        helicity_n: The toroidal mode number of the symmetry you want to achieve.
           The departure from symmetry ``B(helicity_m * theta - nfp * helicity_n * zeta)`` will be reported.
    """

    helicity_m = Integer()
    helicity_n = Integer()

    def __init__(self,
                 boozer: Boozer,
                 s: Union[float, Iterable[float]],
                 s_func: np.ndarray, # len = s, for s amplitude
                 D_func: np.ndarray, # len = (s,n), for D derivative
                 Transfer_Class,     # Mapping expresion
                 helicity_m: int,
                 helicity_n: int,
                 
                 nphi   = 100,       # Phi points Numpoler
                 nalpha = 100,       # alpha points Numper
                 mpol   = 30,        # Boozer, Poloidal modes
                 ntor   = 30         # Boozer, Toroidal modes
                ) -> None:
        self.boozer = boozer
        self.helicity_m = helicity_m
        self.helicity_n = helicity_n

        self.s_func = s_func
        self.D_func = D_func
        self.Transfer_Class = Transfer_Class

        self.nphi = nphi
        self.nalpha = nalpha
        self.mpol = mpol
        self.ntor = ntor

        lower_bounds = -1.2*np.ones((len(s)+len(s)*D_func.shape[1])) # FOR D VALUE
        lower_bounds[:len(s_func)] = 0.5*s_func
        print(lower_bounds)
        upper_bounds = np.zeros((len(s)+len(s)*D_func.shape[1]))+1.2#+np.pi*0.8 # FOR D VALUE
        upper_bounds[:len(s_func)] = 1.5*s_func
        print(upper_bounds)
        
        # If s is not already iterable, make it so:
        try:
            iter(s)
        except:
            s = [s]
        self.s = s
        boozer.register(s)
        # NOTE: The class 'Boozer' maps the normalized s-index to magnetic surface 
        # indices with a length of vmec.ns. For omnigenity mapping, iota values must 
        # be sampled directly on these magnetic surfaces to avoid interpolation.
        # The magnetic surfaces are reconstructed in a manner consistent with the 
        # 'Boozer' class, and the corresponding boozer.iota values are then extracted
        ns_vmec = np.max(boozer.equil.indata.ns_array)
        s_full = np.linspace(0,1,ns_vmec)
        ds     = s_full[1] - s_full[0]
        s_half = s_full[1:] - 0.5 * ds
        compute_surfs = []
        for ss in s:
            index = np.argmin(np.abs(s_half-ss))
            compute_surfs.append(index)
        compute_surfs = sorted(list(set(compute_surfs)))
        self.compute_surfs = compute_surfs
        #print("dddddddd,",np.ones((self.D_func.shape[0]*self.D_func.shape[1])))
        super().__init__(x0 = self._get_dofs(),
                         depends_on=[boozer],
                         names=self._set_names(),
                         lower_bounds= lower_bounds,
                         upper_bounds = upper_bounds,
                        )

    def _get_dofs(self):
        '''
        Setting initial dofs
        dofs struct like: [s_f1,s_f2,...,s_fs,
                           D_f(1,1),D_f(1,2),...,D_f(1,n),
                           .....,
                           D_f(s,1),D_f(s,2),...,D_f(s,n)]
        Total len = len(s) + len(s)*D_func.shape[1]
        '''
        s_func_flatten = self.s_func.flatten()
        D_func_flatter = self.D_func.flatten()
        return np.concatenate((s_func_flatten,D_func_flatter))
    
    def _set_names(self):
        '''
        Setting local-dofs name
        s_func(0),s_func(1),...,s_func(s),
        D_func(0,0),D_func(0,1),...,D_func(0,n),
        ....
        D_func(s,1),D_func(s,2),...,D_func(s,n)
        '''
        names = []
        slen  = len(self.s)
        Dlen  = self.D_func.shape[1]
        for i in range(slen):
            names += ['s_func({})'.format(i)]
        
        for i in range(slen*Dlen):
            names += ['D_func({},{})'.format(i//Dlen,i%Dlen)]

        return names

    def get_s_func(self):
        dofs = super().x0
        return dofs[:len(self.s)]
    
    def get_D_func(self):
        dofs = super().x0
        return dofs[len(self.s):].reshape(len(self.s),-1)

    def generate_D_func(self,dofs,nx=100,method = 'linear'):
        # 对于单个磁面而言
        N = len(dofs)
        xx = np.linspace(0,np.pi,N,endpoint=True)
        yy = dofs
        f_prime = interp1d(xx,yy,kind=method)
        x = np.linspace(0,np.pi,nx,endpoint=True)
        f = np.zeros(nx)
        for i in range(nx):
            f[i] = quad(f_prime,0,x[i])[0]
        f = (f-f[-1])*np.pi/(f[0]-f[-1])
        f_i = interp1d(x,f,kind=method)
        return f_i
    
    def generate_D_func_limit(self,dof):
        # 对于单个磁面而言
        return lambda eeta: dof*eeta**2 -(1+dof*np.pi)*eeta +np.pi
    
    def generate_D_func_flate(self, dof):
        return lambda eeta: np.where(
            eeta > dof,
            (np.pi) * (eeta - np.pi) / (dof - np.pi),
            np.pi
        )

    
    def symmetryerror_func(self,B,nalpha,nphi,mpol,ntor):
        B_true = np.copy(B)
            #对每个截面的Boozer B进行傅里叶变换
        iffB = np.fft.fft2(B_true)/nalpha/nphi
        iffB = np.real(iffB)

        mpol = mpol-1
        #考虑写死数组长度，减少append所需要的时间
        xm = np.zeros(ntor + mpol*(2*ntor+1)+1)
        xn = np.zeros(ntor + mpol*(2*ntor+1)+1)
        bmnc = np.zeros(ntor + mpol*(2*ntor+1)+1)

        #no append
        bmnc[0] = iffB[0,0]
        xm[0] = 0
        xn[0] = 0

        #no append
        xm[1:ntor+1] = 0
        xn[1:ntor+1] = np.arange(1,ntor+1)
        bmnc[1:ntor+1] = iffB[0,1:ntor+1]*2

        #no append
        xm[ntor+1:] = np.tile(np.arange(1,mpol+1),(2*ntor+1,1)).T.flatten()
        xn[ntor+1:] = np.tile(np.arange(-ntor,ntor+1),(mpol,1)).flatten()
        #bmnc[ntor+1:] = iffB[1:mpol+1,-ntor:ntor+1].flatten()*2
        k = 0
        for j in range(1,mpol+1):
            for i in range(-ntor,ntor+1):
                bmnc[ntor+1+k] = iffB[j,i]*2
                k += 1
        

        symmetric = (xm == 0)
        
        nonsymmetric = np.logical_not(symmetric)

        assert xm[0] == 0
        assert xn[0] == 0
        bnorm = bmnc[0]

        bmnc = bmnc / bnorm

        return bmnc[nonsymmetric]
    
    def J(self)-> RealArray:
        '''
        Carry out the calculation of the Omnigentiy error.

        Returns:
            1D numpy array listing all the normalized mode amplitudes of
            symmetry-breaking Fourier modes of ``|B|``.
        '''
        # Only group leaders do anything:
        if (self.boozer.mpi is not None) and (not self.boozer.mpi.proc0_groups):
            logger.info("This proc is skipping MattMappingOmnigenity.J since it is not a group leader.")
            return np.array([])
        
        # The next line is the expensive part of the calculation:
        self.boozer.run()

        # Get the Boozer spectrum:
        ns = len(self.s)

        nfp = self.boozer.bx.nfp
        #delta = np.pi*3/4
        # delta = np.pi/2*1.2
        #delta = np.pi *5/8
        delta = 0
        fake_eta   = np.linspace(0+delta,2*np.pi-delta,self.nphi,endpoint=False) 
        # delta = np.pi * 1/16
        # fake_eta = np.concatenate((
        #     np.linspace(0+delta0 , np.pi - delta, self.nphi // 2, endpoint=False),
        #     np.linspace(np.pi + delta, 2 * np.pi-delta0, self.nphi // 2, endpoint=False)
        # ))
        fake_theta = np.linspace(0,2*np.pi,self.nalpha,endpoint=False)
        fe,ft      = np.meshgrid(fake_eta,fake_theta)

        D_func_value = self.get_D_func()
        s_func_value = self.get_s_func()

        self.D_update = D_func_value
        self.s_update = s_func_value
        print(">>>>>>>>>>>>>>D",self.D_update)
        print(">>>>>>>>>>>>>>s",self.s_update)

        symmetry_error = []
        B = np.zeros((ns,self.nalpha,self.nphi))
        for si in range(ns) :
            snorm = self.s[si]

            # Mode numpolers
            xm_nyq = self.boozer.bx.xm_b
            xn_nyq = self.boozer.bx.xn_b

            # Fourier components
            bmnc = self.boozer.bx.bmnc_b[:,si]

            # dynamicly get surface iota
            iota = self.boozer.bx.iota[self.compute_surfs[si]]
            # if iota<0.2:
            #     iota = 0.2
            def B_gen(theta_2d,zeta_2d):
                # Construct B by Boozer
                B_cau = np.zeros((self.nalpha,self.nphi))
                for jmn in range(len(bmnc)):
                    m = xm_nyq[jmn]
                    n = xn_nyq[jmn]
                    angle = m * theta_2d - n * zeta_2d     # None-zero M
                    B_cau += bmnc[jmn] * np.cos(angle)
                return B_cau
            
            if self.D_func is None:
                D_expression = lambda eeta: (np.pi - eeta)
            else:
                # D_expression = self.generate_D_func(D_func_value[si],method='linear')
                #D_expression = self.generate_D_func_limit(D_func_value[si])
                #D_expression = self.generate_D_func_flate(D_func_value[si])
                D_expression = lambda eeta: (np.pi - eeta)

            # s_expression = lambda eta,theta: s_func_value[si] *eta * (np.sin(theta\
            #                                                                 +0.6*np.sin(theta)\
            #                                                                 +0.1*np.sin(2*theta)+0.02*np.sin(3*theta)\
            #                                                                 #-0.8*np.sin(theta)\
            #                                                                 #-0.2*np.sin(2*theta)+0.04*np.sin(3*theta)\
            #                                                                  ))
            def spf(eeta):
                from scipy.interpolate import CubicHermiteSpline
                n = 0.6*np.pi
                x = np.array([0,n,np.pi])
                y = np.array([0,1,0.65])
                dydx = np.array([0,0,0])
                chs = CubicHermiteSpline(x,y,dydx)
                return chs(eeta)
            s_expression = lambda eta,theta: s_func_value[si] * eta * (np.sin(theta\
                                                                            #+0.4*np.sin(theta)\
                                                                            #+0.1*np.sin(2*theta)+0.02*np.sin(3*theta)\
                                                                            #-0.8*np.sin(theta)\
                                                                            #-0.2*np.sin(2*theta)+0.04*np.sin(3*theta)\
                                                                             ))

            transfer = self.Transfer_Class(s_expression,D_expression,iota,nfp,self.helicity_m,self.helicity_n)

            zeta2d = transfer.eta_to_zeta_transfor(fake_eta,fake_theta) -np.pi
            thet2d = ft 

            def realtransfor(zeta_cacu_1d,theta_cacu_1d,nfp,M,N):
                """
                MAP ONLY IN 2PI SPACE
                CUT RAEL REGION
                """
                if N == 0:
                    try:
                        M == 1
                    except:
                        M = 1
                        print("Automaticly let M==1;M must be 1 when N = 0!") 
                    theta_real_1d = zeta_cacu_1d
                    nfp = 1 # for TO
                    zeta_real_1d  = theta_cacu_1d/nfp
                else:
                    theta_real_1d = theta_cacu_1d
                    zeta_real_1d  = zeta_cacu_1d/(nfp*N) + (M/N)*theta_real_1d
                return zeta_real_1d,theta_real_1d

            if self.helicity_m * self.helicity_n != 0:
                zeta2d_real,theta2d_real = realtransfor(zeta2d,thet2d,self.helicity_n,self.helicity_m,nfp)
            else:
                zeta2d_real,theta2d_real = realtransfor(zeta2d,thet2d,nfp,self.helicity_m, self.helicity_n)

            B[si] = B_gen(theta2d_real,zeta2d_real)

            B_target = lambda eta: 1*(1 + 0.25 + 0.25*np.cos(eta))
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), clear=True)
            plot_data = [
                (axes[0, 0], zeta2d_real, theta2d_real, B_target(fe), "Target |B| in Boozer"),
                (axes[0, 1], zeta2d, thet2d, B_target(fe), "Target |B| in intermediate"),
                (axes[0, 2], fe, ft, B_target(fe), r"Target |B| in $(\eta,\alpha)$"),
                (axes[1, 0], zeta2d_real, theta2d_real, B[si], "Equilibrium |B| in Boozer"),
                (axes[1, 1], zeta2d, thet2d, B[si], "Equilibrium |B| in intermediate"),
                (axes[1, 2], fe, ft, B[si], r"Equilibrium |B| in $(\eta,\alpha)$"),
            ]
            for ax, x, y, values, title in plot_data:
                im = ax.contour(x, y, values, 30)
                ax.set_title(title)
                fig.colorbar(im, ax=ax)
            fig.tight_layout()
            plt.savefig("processing.png")
            plt.close(fig)

            se = self.symmetryerror_func(B[si],self.nalpha,self.nphi,self.mpol,self.ntor)
            symmetry_error = np.append(symmetry_error,se).flatten()
        
        logger.info("symmetry_error = {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(symmetry_error))
        self.symmetryerror = symmetry_error
        self.B_eta_alpha = np.copy(B)
        return symmetry_error
    
    def make_sure_Bmax_outside(self):
        """
        确保数组B[si]的B_si[:,0]+B_si[:,-1]>B_si[:,int(len(B_si[0])*2)]
        """
        B = self.B_eta_alpha
        nalpha = self.nalpha
        nphi = self.nphi
        ns = len(B)
        target = 0
        for si in range(ns):
            B_si = B[si]
            B_half = B_si[:,int(len(B_si[0])/2)]
            array = B_si[:,0]-B_half
            #计算array中小于0的个数
            target += np.sum(array<=0)
            array = B_si[:,-1]-B_half
            #计算array中小于0的个数
            target += np.sum(array<=0)

        print("Bmaxtarget = ",target)
        return target*1e0
    
class PaperMappingOmnigenity(Optimizable):
    """
    This class using Omnigenity Mapping in PAPER to construct Omnigentiy on
    a given flux surface based on the Boozer spectrum.

    Args:
        boozer: A Boozer object on which the calculation will be based.
        s: The normalized toroidal magnetic flux for the flux surface to analyze. Should be in the range [0, 1].
        helicity_m: The poloidal mode number of the symmetry you want to achive.
           The departure from symmetry ``B(helicity_m * theta - nfp * helicity_n * zeta)`` will be reported.
        helicity_n: The toroidal mode number of the symmetry you want to achieve.
           The departure from symmetry ``B(helicity_m * theta - nfp * helicity_n * zeta)`` will be reported.
    """
    
    helicity_m = Integer()
    helicity_n = Integer()

    def __init__(self,
                 boozer: Boozer,
                 s: Union[float, Iterable[float]],
                 A_dof: np.ndarray, # shape=(ns,), for A amplitude
                 B_dof: np.ndarray, # shape=(ns,n), for B amplitude
                 C_dof: np.ndarray, # shape=(ns,n), for C amplitude
                 helicity_m: int,
                 helicity_n: int,
                 nphi   = 100,       # Phi points Numpoler
                 nalpha = 100,       # alpha points Numper
                 mpol   = 30,        # Boozer, Poloidal modes
                 ntor   = 30         # Boozer, Toroidal modes
                ) -> None:
        self.boozer     = boozer
        self.helicity_m = helicity_m
        self.helicity_n = helicity_n

        self.A_dof      = A_dof
        self.B_dof      = B_dof
        self.C_dof      = C_dof

        self.nphi       = nphi
        self.nalpha     = nalpha
        self.mpol       = mpol
        self.ntor       = ntor

        try:
            iter(s)
        except:
            s = [s]

        self.s = s
        boozer.register(s)

        # NOTE: The class 'Boozer' maps the normalized s-index to magnetic surface 
        # indices with a length of vmec.ns. For omnigenity mapping, iota values must 
        # be sampled directly on these magnetic surfaces to avoid interpolation.
        # The magnetic surfaces are reconstructed in a manner consistent with the 
        # 'Boozer' class, and the corresponding boozer.iota values are then extracted
        ns_vmec = np.max(boozer.equil.indata.ns_array)
        s_full = np.linspace(0,1,ns_vmec)
        ds     = s_full[1] - s_full[0]
        s_half = s_full[1:] - 0.5 * ds
        compute_surfs = []
        for ss in s:
            index = np.argmin(np.abs(s_half-ss))
            compute_surfs.append(index)
        compute_surfs = sorted(list(set(compute_surfs)))
        self.compute_surfs = compute_surfs

        super().__init__(x0 = self._get_dofs(),
                            depends_on=[boozer],
                            names=self._set_names(),
                            )
        
    def _get_dofs(self):
        '''
        Setting initial dofs
        dofs struct like: [A_dof1,A_dof2,...,A_dofs,
                           B_dof(1,1),B_dof(1,2),...,B_dof(1,n),
                           .....,
                           B_dof(s,1),B_dof(s,2),...,B_dof(s,n),
                           C_dof(1,1),C_dof(1,2),...,C_dof(1,n),
                           .....,
                           C_dof(s,1),C_dof(s,2),...,C_dof(s,n)]
        Total len = len(s) + len(s)*B_dof.shape[1] + len(s)*C_dof.shape[1]
        '''
        A_dof_flatten = self.A_dof.flatten()
        B_dof_flatter = self.B_dof.flatten()
        C_dof_flatter = self.C_dof.flatten()
        return np.concatenate((A_dof_flatten,B_dof_flatter,C_dof_flatter))
    
    def _set_names(self):
        '''
        Setting local-dofs name
        A_dof(0),A_dof(1),...,A_dof(s),
        B_dof(0,0),B_dof(0,1),...,B_dof(0,n),
        ....
        B_dof(s,1),B_dof(s,2),...,B_dof(s,n),
        C_dof(0,0),C_dof(0,1),...,C_dof(0,n),
        ....
        C_dof(s,1),C_dof(s,2),...,C_dof(s,n)
        '''
        names = []
        slen  = len(self.s)
        Blen  = self.B_dof.shape[1]
        Clen  = self.C_dof.shape[1]
        for i in range(slen):
            names += ['A_dof({})'.format(i)]
        
        for i in range(slen*Blen):
            names += ['B_dof({},{})'.format(i//Blen,i%Blen)]

        for i in range(slen*Clen):
            names += ['C_dof({},{})'.format(i//Clen,i%Clen)]

        return names
    
    def get_A_dof(self):
        dofs = super().x0
        return dofs[:len(self.A_dof)]
    
    def get_B_dof(self):
        dofs = super().x0
        return dofs[len(self.A_dof):len(self.A_dof)+len(self.B_dof)].reshape(len(self.s),-1)
    
    def get_C_dof(self):
        dofs = super().x0
        return dofs[len(self.A_dof)+len(self.B_dof):].reshape(len(self.s),-1)
    
    def generate_S_shape(self,B_dofs,y):
        """
        Generate S shape for B_dofs
        """
        i_values = np.arange(1, len(B_dofs) + 1)
        S = np.sum(
            B_dofs[:, np.newaxis, np.newaxis]
            * np.sin(
                i_values[:, np.newaxis, np.newaxis] * y[np.newaxis, :, :]
            ),
            axis=0 
        )
        return S
    
    def generate_D_shape(self,C_dofs,x):
        """
        Generate D shape for C_dofs
        """
        i_values = np.arange(0, len(C_dofs))
        D = np.sum(
            C_dofs[:, np.newaxis, np.newaxis]
            * np.cos(
                (2 * i_values + 1)[:, np.newaxis, np.newaxis] * x[np.newaxis, :, :] / 2
            ),
            axis=0 
        )
        return D
    
    def symmetryerror_func(self,B,nalpha,nphi,mpol,ntor):
        B_true = np.copy(B)
            #对每个截面的Boozer B进行傅里叶变换
        iffB = np.fft.fft2(B_true)/nalpha/nphi
        iffB = np.real(iffB)

        mpol = mpol-1
        #考虑写死数组长度，减少append所需要的时间
        xm = np.zeros(ntor + mpol*(2*ntor+1)+1)
        xn = np.zeros(ntor + mpol*(2*ntor+1)+1)
        bmnc = np.zeros(ntor + mpol*(2*ntor+1)+1)

        #no append
        bmnc[0] = iffB[0,0]
        xm[0] = 0
        xn[0] = 0

        #no append
        xm[1:ntor+1] = 0
        xn[1:ntor+1] = np.arange(1,ntor+1)
        bmnc[1:ntor+1] = iffB[0,1:ntor+1]*2

        #no append
        xm[ntor+1:] = np.tile(np.arange(1,mpol+1),(2*ntor+1,1)).T.flatten()
        xn[ntor+1:] = np.tile(np.arange(-ntor,ntor+1),(mpol,1)).flatten()
        #bmnc[ntor+1:] = iffB[1:mpol+1,-ntor:ntor+1].flatten()*2
        k = 0
        for j in range(1,mpol+1):
            for i in range(-ntor,ntor+1):
                bmnc[ntor+1+k] = iffB[j,i]*2
                k += 1
        

        symmetric = (xm == 0)
        
        nonsymmetric = np.logical_not(symmetric)

        assert xm[0] == 0
        assert xn[0] == 0
        bnorm = bmnc[0]

        bmnc = bmnc / bnorm

        return bmnc[nonsymmetric]
        
    def J(self)-> RealArray:
        '''
        Carry out the calculation of the Omnigentiy error.

        Returns:
            1D numpy array listing all the normalized mode amplitudes of
            symmetry-breaking Fourier modes of ``|B|``.
        '''
        # Only group leaders do anything:
        if (self.boozer.mpi is not None) and (not self.boozer.mpi.proc0_groups):
            logger.info("This proc is skipping PaperMappingOmnigenity.J since it is not a group leader.")
            return np.array([])
        
        # The next line is the expensive part of the calculation:
        self.boozer.run()

        # Get the Boozer spectrum:
        ns = len(self.s)

        nfp = self.boozer.bx.nfp
        delta      = 0 # FOR PISWISE OMNIGENITY 
        fake_eta   = np.linspace(0+delta,2*np.pi-delta,self.nphi,endpoint=False)-np.pi 
        fake_theta = np.linspace(0,2*np.pi,self.nalpha,endpoint=False)
        fe,ft      = np.meshgrid(fake_eta,fake_theta)

        A_dof_value = self.get_A_dof()
        B_dof_value = self.get_B_dof()
        C_dof_value = self.get_C_dof()

        symmetry_error = []
        symmetry_error_single = []
        B = np.zeros((ns,self.nalpha,self.nphi))
        for si in range(ns) :
            snorm = self.s[si]

            # Mode numpolers
            xm_nyq = self.boozer.bx.xm_b
            xn_nyq = self.boozer.bx.xn_b

            # Fourier components
            bmnc = self.boozer.bx.bmnc_b[:,si]

            # dynamicly get surface iota
            iota = self.boozer.bx.iota[self.compute_surfs[si]]

        
            def B_gen(theta_2d,zeta_2d):
                # Construct B by Boozer, Only for Stellarator-symmetric case I am LASZY
                B_cau = np.zeros((self.nalpha,self.nphi))
                for jmn in range(len(bmnc)):
                    m = xm_nyq[jmn]
                    n = xn_nyq[jmn]
                    angle = m * theta_2d - n * zeta_2d     # None-zero M
                    B_cau += bmnc[jmn] * np.cos(angle)
                return B_cau
            
            if self.helicity_n == 0: # Toroidal Omnigenity
                x   = fe #+ np.pi
                y   = (ft - x/iota)*nfp
                S   = self.generate_S_shape(B_dof_value[si],y)
                D   = self.generate_D_shape(C_dof_value[si],x) + np.pi-abs(x)
                h_o = x - D * S - A_dof_value[si] * np.sin(y)*(np.pi-np.abs(x))
                theta2d_trans_real = h_o
                zeta2d_trans_real  = ft
            elif self.helicity_m == 0: # Poloidal Omnigenity
                x   = fe
                y   = ft - iota/nfp * x
                S   = self.generate_S_shape(B_dof_value[si],y) + A_dof_value[si]*np.sin(y)
                D   = self.generate_D_shape(C_dof_value[si],x) + np.pi - abs(x)
                h_o = x - D * S
                theta2d_trans_real = ft
                zeta2d_trans_real  = h_o/nfp #+ np.pi/nfp
            else:                       # Helical Omnigenity
                x   = fe
                y   = ft + 1/(1+nfp/iota)*x
                S   = self.generate_S_shape(B_dof_value[si],y)
                D   = self.generate_D_shape(C_dof_value[si],x) 
                h_o = x - D * S - A_dof_value[si]*np.sin(y)*(np.pi-abs(x))
                theta2d_trans_real = ft
                zeta2d_trans_real = -(h_o + ft)/nfp


            B[si] =  B_gen(theta2d_trans_real,zeta2d_trans_real)    


            '''---------------------------------------
                        PLOT EVERYSTEP START
            ------------------------------------------'''
            B_target = lambda eta: 1*(1 + 0.25 + 0.25*np.cos(eta-np.pi))
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), clear=True)
            plot_data = [
                (axes[0, 0], zeta2d_trans_real, theta2d_trans_real, B_target(fe), "Target |B| in Boozer"),
                (axes[0, 1], h_o, ft, B_target(fe), "Target |B| in intermediate"),
                (axes[0, 2], fe, ft, B_target(fe), r"Target |B| in $(\eta,\alpha)$"),
                (axes[1, 0], zeta2d_trans_real, theta2d_trans_real, B[si], "Equilibrium |B| in Boozer"),
                (axes[1, 1], h_o, ft, B[si], "Equilibrium |B| in intermediate"),
                (axes[1, 2], fe, ft, B[si], r"Equilibrium |B| in $(\eta,\alpha)$"),
            ]
            for ax, x, y, values, title in plot_data:
                im = ax.contour(x, y, values, 30)
                ax.set_title(title)
                fig.colorbar(im, ax=ax)
            fig.tight_layout()
            plt.savefig("processing_si={}.png".format(si))
            plt.close(fig)
            
            '''---------------------------------------
                        PLOT EVERYSTEP END
            ------------------------------------------'''

            se = self.symmetryerror_func(B[si],self.nalpha,self.nphi,self.mpol,self.ntor)

            symmetry_error_single.append(np.sum(se*se))             # THIS FOR surface sum
            symmetry_error = np.append(symmetry_error,se).flatten() # THIS FOR EVERY BMN
        
        logger.info("symmetry_error = {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<".format(symmetry_error))
        self.symmetryerror = symmetry_error
        self.symmetry_error_single = symmetry_error_single
        self.B_eta_alpha = np.copy(B)
        return symmetry_error
    
    def total(self):
        self.J()
        return self.symmetry_error_single


    def make_sure_Bmax_outside(self):
        """
        确保数组B[si]的B_si[:,0]+B_si[:,-1]>B_si[:,int(len(B_si[0])*2)]
        """
        B = self.B_eta_alpha
        nalpha = self.nalpha
        nphi = self.nphi
        ns = len(B)
        target = 0
        for si in range(ns):
            B_si = B[si]
            B_half = B_si[:,int(len(B_si[0])/2)]
            array = B_si[:,0]-B_half
            #计算array中小于0的个数
            target += np.sum(array<=0)
            array = B_si[:,-1]-B_half
            #计算array中小于0的个数
            target += np.sum(array<=0)

        print("Bmaxtarget = ",target)
        return target*1e0


class _HiddenSymmetryMappingBase(Optimizable):
    """Common SIMSOPT plumbing for mapping-based omnigenity objectives."""

    helicity_m = Integer()
    helicity_n = Integer()

    def _init_common(
        self,
        boozer,
        s,
        helicity_m,
        helicity_n,
        nphi,
        nalpha,
        mpol,
        ntor,
        stell_type,
        xpoint,
        fit_type,
        plot,
        plot_filename,
    ):
        self.boozer = boozer
        self.helicity_m = int(helicity_m)
        self.helicity_n = int(helicity_n)
        self.nphi = int(nphi)
        self.nalpha = int(nalpha)
        self.mpol = int(mpol)
        self.ntor = int(ntor)
        self.stell_type = self._canonical_stell_type(stell_type)
        self.xpoint = None if xpoint is None else float(xpoint)
        self.fit_type = self._canonical_fit_type(fit_type)
        self.plot = bool(plot)
        self.plot_filename = plot_filename

        try:
            iter(s)
        except TypeError:
            s = [s]
        self.s = list(s)
        self.boozer.register(self.s)

        ns_vmec = np.max(boozer.equil.indata.ns_array)
        s_full = np.linspace(0, 1, ns_vmec)
        ds = s_full[1] - s_full[0]
        s_half = s_full[1:] - 0.5 * ds
        compute_surfs = []
        for ss in self.s:
            compute_surfs.append(np.argmin(np.abs(s_half - ss)))
        self.compute_surfs = sorted(list(set(compute_surfs)))

    @staticmethod
    def _canonical_stell_type(stell_type):
        aliases = {"qo": "QO", "pwo": "pwO", "ps": "PS"}
        key = str(stell_type).lower()
        if key not in aliases:
            raise ValueError(
                "stell_type must be one of 'QO', 'pwO', or 'PS', "
                f"got {stell_type} instead."
            )
        return aliases[key]

    @staticmethod
    def _canonical_fit_type(fit_type):
        aliases = {"1d": "1D", "2d": "2D"}
        key = str(fit_type).lower()
        if key not in aliases:
            raise ValueError(f"fit_type must be '1D' or '2D', got {fit_type}.")
        return aliases[key]

    @staticmethod
    def _surface_coeffs(values, length, ns, name, default=0.0):
        length = int(length)
        if length < 1:
            raise ValueError(f"{name}_len must be >= 1")
        if values is None:
            return np.full((ns, length), default, dtype=float)

        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            if length != 1:
                raise ValueError(f"scalar {name} is only valid when {name}_len == 1")
            return np.full((ns, 1), float(arr), dtype=float)
        if arr.ndim == 1:
            if arr.size == length:
                return np.tile(arr.reshape(1, length), (ns, 1))
            if arr.size == ns * length:
                return arr.reshape(ns, length)
        if arr.ndim == 2 and arr.shape == (ns, length):
            return arr
        raise ValueError(
            f"{name} must have shape ({length},), ({ns}, {length}), "
            f"or ({ns * length},); got {arr.shape}."
        )

    def _active_specs(self):
        raise NotImplementedError

    def _coefficients_from_dofs(self):
        coeffs = {
            "S_list": np.array(getattr(self, "S_list0", np.zeros((len(self.s), 1)))),
            "D_list": np.array(getattr(self, "D_list0", np.zeros((len(self.s), 1)))),
            "P_list": np.array(getattr(self, "P_list0", np.zeros((len(self.s), 1)))),
            "F_list": np.array(getattr(self, "F_list0", np.zeros((len(self.s), 1)))),
        }
        x = self.local_full_x
        offset = 0
        for name, shape in self._active_specs():
            size = int(np.prod(shape))
            coeffs[name] = x[offset : offset + size].reshape(shape)
            offset += size
        return coeffs

    def _initial_dofs_and_names(self):
        arrays = []
        names = []
        for name, shape in self._active_specs():
            arr = np.asarray(getattr(self, name + "0"), dtype=float)
            arrays.append(arr.flatten())
            for si in range(shape[0]):
                for ci in range(shape[1]):
                    names.append(f"{name}({si},{ci})")
        if not arrays:
            return np.array([]), []
        return np.concatenate(arrays), names

    @staticmethod
    def _sine_series(coeffs, y):
        coeffs = np.asarray(coeffs, dtype=float)
        i = np.arange(1, coeffs.size + 1, dtype=float)
        return np.sum(coeffs[:, None, None] * np.sin(i[:, None, None] * y), axis=0)

    @staticmethod
    def _fold_0_pi(x):
        twopi = 2 * np.pi
        x = np.mod(x, twopi)
        return np.where(x <= np.pi, x, twopi - x)

    def _eta_alpha_grid(self):
        if self.stell_type == "pwO":
            if self.xpoint is None:
                raise ValueError("xpoint must be supplied for stell_type='pwO'")
            return self._eta_alpha_grid_pwo()
        return self._eta_alpha_grid_full()

    def _eta_alpha_grid_full(self):
        raise NotImplementedError

    def _eta_alpha_grid_pwo(self):
        raise NotImplementedError

    def _map_to_boozer(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        raise NotImplementedError

    def _map_to_intermediate(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        raise NotImplementedError

    @staticmethod
    def _validate_iota(iota, context):
        if np.isclose(iota, 0.0):
            raise ValueError(f"iota must be nonzero for {context}")

    @staticmethod
    def _B_from_boozer_modes(theta, zeta, xm, xn, bmnc):
        B = np.zeros_like(theta, dtype=float)
        for m, n, b in zip(xm, xn, bmnc):
            B += b * np.cos(m * theta - n * zeta)
        return B

    @staticmethod
    def _symmetry_error(B, mpol, ntor):
        nalpha, neta = B.shape
        iffB = np.real(np.fft.fft2(B)) / (nalpha * neta)

        mpol = mpol - 1
        nmodes = ntor + mpol * (2 * ntor + 1) + 1
        xm = np.zeros(nmodes)
        bmnc = np.zeros(nmodes)

        bmnc[0] = iffB[0, 0]
        bmnc[1 : ntor + 1] = 2 * iffB[0, 1 : ntor + 1]
        xm[ntor + 1 :] = np.tile(
            np.arange(1, mpol + 1), (2 * ntor + 1, 1)
        ).T.flatten()

        k = 0
        for j in range(1, mpol + 1):
            for i in range(-ntor, ntor + 1):
                bmnc[ntor + 1 + k] = 2 * iffB[j, i]
                k += 1

        bnorm = bmnc[0]
        if np.isclose(bnorm, 0.0):
            raise ValueError("The mean |B| on the eta-alpha grid is zero.")
        bmnc = bmnc / bnorm
        return bmnc[xm != 0]

    @staticmethod
    def _symmetry_error_alpha_only(B, mpol):
        nalpha, _ = B.shape
        alpha = np.linspace(0, 2 * np.pi, nalpha, endpoint=False)
        bnorm = np.mean(B)
        if np.isclose(bnorm, 0.0):
            raise ValueError("The mean |B| on the eta-alpha grid is zero.")

        coeffs = []
        for m in range(1, mpol):
            cos_m = np.cos(m * alpha)[:, None]
            sin_m = np.sin(m * alpha)[:, None]
            coeffs.append(2 * np.mean(B * cos_m, axis=0) / bnorm)
            coeffs.append(2 * np.mean(B * sin_m, axis=0) / bnorm)
        if not coeffs:
            return np.array([])
        return np.concatenate(coeffs)

    def _target_B(self, eta):
        return 1 + 0.25 * np.cos(eta)

    @staticmethod
    def _levels(values):
        vmin = np.nanmin(values)
        vmax = np.nanmax(values)
        if np.isclose(vmin, vmax):
            return 30
        return np.linspace(vmin, vmax, 31)

    @classmethod
    def _contour_panel(cls, ax, x, y, values, title, xlabel, ylabel):
        im = ax.contour(x, y, values, levels=cls._levels(values))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return im

    def _first_period_boozer_grid(self, xm, xn, bmnc, nfp):
        theta = np.linspace(0, 2 * np.pi, self.nalpha, endpoint=True)
        zeta = np.linspace(0, 2 * np.pi / nfp, self.nphi, endpoint=True)
        zeta2d, theta2d = np.meshgrid(zeta, theta, indexing="xy")
        B = self._B_from_boozer_modes(theta2d, zeta2d, xm, xn, bmnc)
        return theta2d, zeta2d, B

    def _plot_fields(
        self,
        si,
        eta2d,
        alpha2d,
        theta_raw,
        zeta_raw,
        theta_mid,
        zeta_mid,
        B_raw,
        nfp,
        xm,
        xn,
        bmnc,
    ):
        B_target = self._target_B(eta2d)
        theta_period, zeta_period, B_period = self._first_period_boozer_grid(
            xm, xn, bmnc, nfp
        )
        fig, axes = plt.subplots(3, 3, figsize=(15, 12), clear=True)

        panels = [
            (
                axes[0, 0], eta2d, alpha2d,
                B_target,
                r"Target |B| in $(\eta,\alpha)$",
                r"$\eta$",
                r"$\alpha$",
            ),
            (
                axes[0, 1], zeta_mid, theta_mid,
                B_target,
                "Target |B| in intermediate",
                r"$\tilde{\zeta}$",
                r"$\tilde{\theta}$",
            ),
            (
                axes[0, 2], zeta_raw, theta_raw,
                B_target,
                "Target |B| in raw Boozer",
                r"$\zeta_{Boozer}$",
                r"$\theta_{Boozer}$",
            ),
            (
                axes[1, 0], eta2d, alpha2d,
                B_raw,
                r"Equilibrium |B| in $(\eta,\alpha)$",
                r"$\eta$",
                r"$\alpha$",
            ),
            (
                axes[1, 1], zeta_mid, theta_mid,
                B_raw,
                "Equilibrium |B| in intermediate",
                r"$\tilde{\zeta}$",
                r"$\tilde{\theta}$",
            ),
            (
                axes[1, 2], zeta_raw, theta_raw,
                B_raw,
                "Equilibrium |B| in raw Boozer",
                r"$\zeta_{Boozer}$",
                r"$\theta_{Boozer}$",
            ),
            (
                axes[2, 1], zeta_period, theta_period,
                B_period,
                "Equilibrium |B| in first Boozer period",
                r"$\zeta_{Boozer}$",
                r"$\theta_{Boozer}$",
            ),
        ]

        axes[2, 0].axis("off")
        axes[2, 2].axis("off")
        for ax, x, y, values, title, xlabel, ylabel in panels:
            im = self._contour_panel(ax, x, y, values, title, xlabel, ylabel)
            fig.colorbar(im, ax=ax)

        fig.tight_layout()
        filename = self.plot_filename.format(si=si)
        fig.savefig(filename)
        plt.close(fig)


    def J(self):
        """Return normalized symmetry-breaking Fourier amplitudes of |B|."""
        if (self.boozer.mpi is not None) and (not self.boozer.mpi.proc0_groups):
            logger.info("%s.J skipped on a non-leader MPI group.", type(self).__name__)
            return np.array([])

        self.boozer.run()
        nfp = self.boozer.bx.nfp
        eta2d, alpha2d = self._eta_alpha_grid()
        coeffs = self._coefficients_from_dofs()

        symmetry_error = []
        B_all = []
        theta_raw_all = []
        zeta_raw_all = []
        for si in range(len(self.s)):
            xm = self.boozer.bx.xm_b
            xn = self.boozer.bx.xn_b
            bmnc = self.boozer.bx.bmnc_b[:, si]
            iota = self.boozer.bx.iota[self.compute_surfs[si]]

            theta_raw, zeta_raw = self._map_to_boozer(
                eta2d, alpha2d, iota, nfp, coeffs, si
            )
            theta_mid, zeta_mid = self._map_to_intermediate(
                eta2d, alpha2d, iota, nfp, coeffs, si
            )
            B = self._B_from_boozer_modes(theta_raw, zeta_raw, xm, xn, bmnc)
            if self.fit_type == "1D":
                symmetry_error.append(self._symmetry_error_alpha_only(B, self.mpol))
            else:
                symmetry_error.append(self._symmetry_error(B, self.mpol, self.ntor))
            if self.plot:
                self._plot_fields(
                    si,
                    eta2d,
                    alpha2d,
                    theta_raw,
                    zeta_raw,
                    theta_mid,
                    zeta_mid,
                    B,
                    nfp,
                    xm,
                    xn,
                    bmnc,
                )
            B_all.append(B)
            theta_raw_all.append(theta_raw)
            zeta_raw_all.append(zeta_raw)

        self.eta_grid = eta2d
        self.alpha_grid = alpha2d
        self.theta_B = np.asarray(theta_raw_all)
        self.zeta_B = np.asarray(zeta_raw_all)
        self.B_eta_alpha = np.asarray(B_all)
        self.symmetryerror = np.concatenate(symmetry_error)
        return self.symmetryerror

    def total(self):
        err = self.J()
        return np.sum(err * err)


class OOPSMappingOmnigenity(_HiddenSymmetryMappingBase):
    """OOPS mapping objective with QO, pwO, and PS targets."""

    def __init__(
        self,
        boozer,
        s,
        helicity_m,
        helicity_n,
        S_len=1,
        D_len=1,
        P_len=1,
        F_len=1,
        S_list=None,
        D_list=None,
        P_list=None,
        F_list=None,
        S_func=None,
        D_func=None,
        P_func=None,
        F_func=None,
        stell_type="QO",
        xpoint=None,
        nphi=100,
        nalpha=100,
        mpol=30,
        ntor=30,
        fit_type="2D",
        plot=True,
        plot_filename="processing_si={si}.png",
        zeta_shift=0.0,
        theta_shift=0.0,
    ):
        self._init_common(
            boozer, s, helicity_m, helicity_n, nphi, nalpha, mpol, ntor,
            stell_type, xpoint, fit_type, plot, plot_filename
        )
        if self.stell_type == "pwO" and (
            self.xpoint is None or not (0 < self.xpoint <= np.pi)
        ):
            raise ValueError("xpoint must satisfy 0 < xpoint <= pi for OOPS pwO")
        if self.stell_type == "pwO" and P_func is None and int(P_len) != 1:
            raise ValueError("Default OOPS P_func requires P_len = 1")
        for name, func in {
            "S_func": S_func,
            "D_func": D_func,
            "P_func": P_func,
            "F_func": F_func,
        }.items():
            if func is not None and not callable(func):
                raise ValueError(f"{name} must be callable")

        ns = len(self.s)
        self.S_list0 = self._surface_coeffs(S_list, S_len, ns, "S_list")
        self.D_list0 = self._surface_coeffs(D_list, D_len, ns, "D_list")
        self.P_list0 = self._surface_coeffs(P_list, P_len, ns, "P_list")
        self.F_list0 = self._surface_coeffs(F_list, F_len, ns, "F_list")
        self.S_func = S_func
        self.D_func = D_func
        self.P_func = P_func
        self.F_func = F_func
        
        self.zeta_shift = zeta_shift
        self.theta_shift = theta_shift

        x0, names = self._initial_dofs_and_names()
        super().__init__(x0=x0, depends_on=[boozer], names=names)

    def _active_specs(self):
        ns = len(self.s)
        if self.stell_type == "QO":
            return [
                ("S_list", (ns, self.S_list0.shape[1])),
                ("D_list", (ns, self.D_list0.shape[1])),
            ]
        if self.stell_type == "pwO":
            return [
                ("S_list", (ns, self.S_list0.shape[1])),
                ("D_list", (ns, self.D_list0.shape[1])),
                ("P_list", (ns, self.P_list0.shape[1])),
            ]
        return [("F_list", (ns, self.F_list0.shape[1]))]

    def _eta_alpha_grid_full(self):
        eta = np.linspace(-np.pi, np.pi, self.nphi, endpoint=False)
        alpha = np.linspace(0, 2 * np.pi, self.nalpha, endpoint=False)
        return np.meshgrid(eta, alpha, indexing="xy")

    def _eta_alpha_grid_pwo(self):
        eta = np.linspace(-self.xpoint, self.xpoint, self.nphi, endpoint=False)
        alpha = np.linspace(0, 2 * np.pi, self.nalpha, endpoint=False)
        return np.meshgrid(eta, alpha, indexing="xy")

    def _eval_S(self, y, S_list):
        if self.S_func is None:
            return self._sine_series(S_list, y)
        return self.S_func(y, S_list)

    def _eval_D(self, x, D_list):
        # OOPS D is specified on x in [0, pi]; signed eta is completed evenly.
        x = np.abs(x)
        if self.D_func is None:
            return np.pi - x
        return self.D_func(x, D_list)

    def _eval_P(self, eta, P_list):
        if self.P_func is None:
            if len(P_list) != 1:
                raise ValueError("Default OOPS P_func requires P_list length 1")
            p = P_list[0]
            return eta * (p * np.abs(eta) - p * np.pi + 1)
        return self.P_func(eta, P_list)

    def _eval_F(self, alpha, F_list):
        if self.F_func is None:
            return self._sine_series(F_list, alpha)
        return self.F_func(alpha, F_list)

    def _map_qo(self, eta, alpha, iota, nfp, S_list, D_list):
        theta_tilde, zeta_tilde = self._intermediate_qo(
            eta, alpha, iota, nfp, S_list, D_list
        )
        return self._oops_effective_to_boozer(theta_tilde, zeta_tilde, nfp)

    def _intermediate_qo(self, eta, alpha, iota, nfp, S_list, D_list):
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            self._validate_iota(iota, "OOPS TO")
            y = (alpha - eta / iota) * nfp
        elif M == 0:
            y = alpha - iota / nfp * eta
        else:
            self._validate_iota(iota, "OOPS HO")
            y = alpha + iota / (iota + nfp) * eta
        theta_tilde = alpha
        zeta_tilde = eta - self._eval_D(eta, D_list) * self._eval_S(y, S_list)
        return theta_tilde, zeta_tilde

    def _oops_effective_to_boozer(self, theta_tilde, zeta_tilde, nfp):
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            return zeta_tilde + self.theta_shift, theta_tilde + self.zeta_shift
        if M == 0:
            return theta_tilde + self.theta_shift, zeta_tilde / nfp + self.zeta_shift
        return theta_tilde + self.theta_shift, -(zeta_tilde + theta_tilde) / nfp + self.zeta_shift

    def _map_pwo(self, eta, alpha, iota, nfp, S_list, D_list, P_list):
        theta_tilde, zeta_tilde = self._intermediate_pwo(
            eta, alpha, iota, nfp, S_list, D_list, P_list
        )
        return self._oops_effective_to_boozer(theta_tilde, zeta_tilde, nfp)

    def _intermediate_pwo(self, eta, alpha, iota, nfp, S_list, D_list, P_list):
        eta_star = self._eval_P(eta, P_list)
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            self._validate_iota(iota, "OOPS pwO TO")
            y = (alpha - eta_star / iota) * nfp
        elif M == 0:
            y = alpha - iota / nfp * eta_star
        else:
            self._validate_iota(iota, "OOPS pwO HO")
            y = alpha + iota / (iota + nfp) * eta_star
        theta_tilde = alpha
        zeta_tilde = eta_star - self._eval_D(eta, D_list) * self._eval_S(y, S_list)
        return theta_tilde, zeta_tilde

    def _map_ps(self, eta, alpha, nfp, F_list):
        theta_mid, zeta_mid = self._intermediate_ps(eta, alpha, F_list)
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            return zeta_mid, theta_mid / nfp
        if M == 0:
            return theta_mid, zeta_mid / nfp
        return theta_mid, -(zeta_mid + theta_mid) / nfp

    def _intermediate_ps(self, eta, alpha, F_list):
        h_ps = eta + self._eval_F(alpha, F_list)
        return alpha, h_ps

    def _map_to_boozer(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        if self.stell_type == "QO":
            return self._map_qo(
                eta2d, alpha2d, iota, nfp,
                coeffs["S_list"][si], coeffs["D_list"][si]
            )
        if self.stell_type == "pwO":
            return self._map_pwo(
                eta2d, alpha2d, iota, nfp,
                coeffs["S_list"][si], coeffs["D_list"][si], coeffs["P_list"][si]
            )
        return self._map_ps(eta2d, alpha2d, nfp, coeffs["F_list"][si])

    def _map_to_intermediate(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        if self.stell_type == "QO":
            return self._intermediate_qo(
                eta2d, alpha2d, iota, nfp,
                coeffs["S_list"][si], coeffs["D_list"][si]
            )
        if self.stell_type == "pwO":
            return self._intermediate_pwo(
                eta2d, alpha2d, iota, nfp,
                coeffs["S_list"][si], coeffs["D_list"][si], coeffs["P_list"][si]
            )
        return self._intermediate_ps(eta2d, alpha2d, coeffs["F_list"][si])

    def _target_B(self, eta):
        return 1 - 0.25 * np.cos(eta)


class LCFormMappingOmnigenity(_HiddenSymmetryMappingBase):
    """Landreman-Catto/LCForm mapping objective with QO, pwO, and PS targets."""

    def __init__(
        self,
        boozer,
        s,
        helicity_m,
        helicity_n,
        S_len=1,
        D_len=1,
        F_len=1,
        S_list=None,
        D_list=None,
        F_list=None,
        S_func=None,
        D_func=None,
        F_func=None,
        stell_type="QO",
        xpoint=None,
        nphi=100,
        nalpha=100,
        mpol=30,
        ntor=30,
        fit_type="2D",
        plot=True,
        plot_filename="processing_si={si}.png",
        zeta_shift=0.0,
        theta_shift=0.0,
        
    ):
        self._init_common(
            boozer, s, helicity_m, helicity_n, nphi, nalpha, mpol, ntor,
            stell_type, xpoint, fit_type, plot, plot_filename
        )
        if self.stell_type == "pwO" and (
            self.xpoint is None or not (0 < self.xpoint < np.pi)
        ):
            raise ValueError("xpoint must satisfy 0 < xpoint < pi for LCForm pwO")
        for name, func in {
            "S_func": S_func,
            "D_func": D_func,
            "F_func": F_func,
        }.items():
            if func is not None and not callable(func):
                raise ValueError(f"{name} must be callable")

        ns = len(self.s)
        self.S_list0 = self._surface_coeffs(S_list, S_len, ns, "S_list")
        self.D_list0 = self._surface_coeffs(D_list, D_len, ns, "D_list")
        self.F_list0 = self._surface_coeffs(F_list, F_len, ns, "F_list")
        self.P_list0 = np.zeros((ns, 1))
        self.S_func = S_func
        self.D_func = D_func
        self.F_func = F_func
        
        self.zeta_shift = zeta_shift
        self.theta_shift = theta_shift

        x0, names = self._initial_dofs_and_names()
        super().__init__(x0=x0, depends_on=[boozer], names=names)

    def _active_specs(self):
        ns = len(self.s)
        if self.stell_type in ["QO", "pwO"]:
            return [
                ("S_list", (ns, self.S_list0.shape[1])),
                ("D_list", (ns, self.D_list0.shape[1])),
            ]
        return [("F_list", (ns, self.F_list0.shape[1]))]

    def _eta_alpha_grid_full(self):
        eta = np.linspace(0, 2 * np.pi, self.nphi, endpoint=False)
        alpha = np.linspace(0, 2 * np.pi, self.nalpha, endpoint=False)
        return np.meshgrid(eta, alpha, indexing="xy")

    def _eta_alpha_grid_pwo(self):
        eta = np.linspace(self.xpoint, 2 * np.pi - self.xpoint, self.nphi, endpoint=False)
        alpha = np.linspace(0, 2 * np.pi, self.nalpha, endpoint=False)
        return np.meshgrid(eta, alpha, indexing="xy")

    def _eval_S(self, x, y, S_list):
        x = self._fold_0_pi(x)
        if self.S_func is None:
            return x * self._sine_series(S_list, y)
        return self.S_func(x, y, S_list)

    def _eval_D(self, x, D_list):
        x = self._fold_0_pi(x)
        if self.D_func is None:
            return np.pi - x
        return self.D_func(x, D_list)

    def _eval_F(self, alpha, F_list):
        if self.F_func is None:
            return self._sine_series(F_list, alpha)
        return self.F_func(alpha, F_list)

    def _iota_eff(self, iota, nfp):
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            self._validate_iota(iota, "LCForm TO")
            return nfp / iota
        denom = (N - iota * M) * nfp
        if np.isclose(denom, 0.0):
            raise ValueError("LCForm effective iota denominator is zero")
        return iota / denom

    def _effective_to_boozer(self, theta_eff, zeta_eff, nfp):
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            theta_B = zeta_eff
            zeta_B = theta_eff / nfp
            return theta_B + self.theta_shift, zeta_B + self.zeta_shift
        theta_B = theta_eff
        zeta_B = zeta_eff / (N * nfp) + (M / N) * theta_B
        return theta_B + self.theta_shift, zeta_B + self.zeta_shift

    def _map_lc_qo(self, eta, alpha, iota, nfp, S_list, D_list):
        theta_eff, zeta_eff = self._intermediate_lc_qo(
            eta, alpha, iota, nfp, S_list, D_list
        )
        return self._effective_to_boozer(theta_eff, zeta_eff, nfp)

    def _intermediate_lc_qo(self, eta, alpha, iota, nfp, S_list, D_list):
        twopi = 2 * np.pi
        theta_eff = alpha
        iota_eff = self._iota_eff(iota, nfp)

        D_eta = self._eval_D(eta, D_list)
        eta_mirror = twopi - eta
        D_mirror = self._eval_D(eta_mirror, D_list)

        S_low = self._eval_S(eta, theta_eff + iota_eff * D_eta, S_list)
        zeta_low = np.pi - S_low - D_eta

        S_up = self._eval_S(
            eta_mirror, -theta_eff + iota_eff * D_mirror, S_list
        )
        zeta_up = np.pi + S_up + D_mirror

        zeta_eff = np.where(eta <= np.pi, zeta_low, zeta_up)
        return theta_eff, zeta_eff

    def _map_lc_ps(self, eta, alpha, nfp, F_list):
        h_ps = eta + self._eval_F(alpha, F_list)
        M = self.helicity_m
        N = self.helicity_n
        if N == 0:
            return h_ps, alpha / nfp
        if M == 0:
            return alpha, h_ps / nfp
        return alpha, (h_ps + alpha) / nfp

    def _intermediate_lc_ps(self, eta, alpha, F_list):
        h_ps = eta + self._eval_F(alpha, F_list)
        return alpha, h_ps

    def _map_to_boozer(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        if self.stell_type == "PS":
            return self._map_lc_ps(eta2d, alpha2d, nfp, coeffs["F_list"][si])
        return self._map_lc_qo(
            eta2d, alpha2d, iota, nfp,
            coeffs["S_list"][si], coeffs["D_list"][si]
        )

    def _map_to_intermediate(self, eta2d, alpha2d, iota, nfp, coeffs, si):
        if self.stell_type == "PS":
            return self._intermediate_lc_ps(
                eta2d, alpha2d, coeffs["F_list"][si]
            )
        return self._intermediate_lc_qo(
            eta2d, alpha2d, iota, nfp,
            coeffs["S_list"][si], coeffs["D_list"][si]
        )



def MirrorRatioPen(vmec,t=0.21):
    """
    Return (Δ - t) if Δ > t, else return zero.
    vmec        -   VMEC object
    t           -   Threshold mirror ratio, above which the penalty is nonzero
    """
    vmec.run()
    xm_nyq = vmec.wout.xm_nyq
    xn_nyq = vmec.wout.xn_nyq
    bmnc = vmec.wout.bmnc.T
    bmns = 0*bmnc
    nfp = vmec.wout.nfp
    
    Ntheta = 100
    Nphi = 100
    thetas = np.linspace(0,2*np.pi,Ntheta)
    phis = np.linspace(0,2*np.pi/nfp,Nphi)
    phis2D,thetas2D=np.meshgrid(phis,thetas)
    b = np.zeros([Ntheta,Nphi])
    for imode in range(len(xn_nyq)):
        angles = xm_nyq[imode]*thetas2D - xn_nyq[imode]*phis2D
        b += bmnc[1,imode]*np.cos(angles) + bmns[1,imode]*np.sin(angles)
    Bmax = np.max(b)
    Bmin = np.min(b)
    m = (Bmax-Bmin)/(Bmax+Bmin)
    print("Mirror =",m)
    pen = np.max([0,m-t])
    return pen









    





        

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

__all__ = ['OmnigenityLineTransWithNfp','MattMappingOmnigenity','PaperMappingOmnigenity','MirrorRatioPen']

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

            plt.cla()
            fig = plt.figure(figsize=(10,10),clear=True)
            ax1 = fig.add_subplot(321)
            ax1.set_title('B_original')
            ax1.contour(B_gen(ft,fe),20)

            ax2 = fig.add_subplot(323)
            ax2.set_title('zeta_transfer')
            ax2.contour(zeta2d,50)

            # ax5 = fig.add_subplot(324)
            # ax5.set_title('zeta_real')
            # ax5.text(0.5,0.5,np.max(zeta2d_real),fontsize=20)
            # ax5.contour(zeta2d_real,50)

            ax6 = fig.add_subplot(324)
            ax6.set_title('D_func')
            xpi = np.linspace(0,np.pi,100)
            ax6.plot(xpi,D_expression(xpi))

            # ax3 = fig.add_subplot(325)
            # ax3.set_title('B_Mspace')
            # ax3.contour(B_gen(zeta2d,theta2d),50)

            B_target = lambda eta: 1*(1 + 0.25 + 0.25*np.cos(eta))
            ax3 = fig.add_subplot(325)
            ax3.set_title('B_Target')
            ax3.contour(zeta2d
                        ,thet2d,B_target(fe),50)

            ax4 = fig.add_subplot(326)
            ax4.set_title('B_real')
            ax4.contour(B[si],50)
            
            plt.savefig("processing.png")
            fig.clf()
            plt.close()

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
            fig = plt.figure(figsize=(10,10),clear=True)

            ax1 = fig.add_subplot(321)
            ax1.set_title('EQ BOOZER')
            EQ = ax1.contour(fe,ft,B_gen(ft,fe),20)
            fig.colorbar(EQ,ax=ax1)

            ax2 = fig.add_subplot(322)
            ax2.set_title('Target BOOZER')
            ax2.contour(zeta2d_trans_real,theta2d_trans_real,B_target(fe),20)

            ax3 = fig.add_subplot(323)
            ax3.set_title('zeta_transfer')
            ax3.contour(zeta2d_trans_real,50)

            ax6 = fig.add_subplot(324)
            ax6.set_title('D_func')
            xpi = np.linspace(0,np.pi,100)
            if D.ndim == 2:
                ax6.contour(D)
            else:
                x = np.linspace(0, len(D), len(D))
                ax6.plot(x, D, label='1D Data')


            ax3 = fig.add_subplot(325)
            ax3.set_title('B_Target')
            ax3.contour( h_o,ft,B_target(fe),50)

            ax4 = fig.add_subplot(326)
            ax4.set_title('EQ ETA_ALPHA')
            ax4.contour(fe,ft,B[si],50)
            plt.tight_layout()
            plt.savefig("processing_si={}.png".format(si))
            fig.clf()
            plt.close()
            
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









    





        


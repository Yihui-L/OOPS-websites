import numpy as np
import logging
import os
from simsopt.util       import MpiPartition
from simsopt.mhd        import Vmec,Boozer
from simsopt.objectives import LeastSquaresProblem
from simsopt.solve      import least_squares_mpi_solve
from oops_simsopt       import PaperMappingOmnigenity

mpi = MpiPartition()
mpi.write()

filename = os.path.join(os.path.dirname(__file__), 'inputs', 'input.nfp2_QA')
vmec = Vmec(filename, mpi=mpi)
vmec.verbose = mpi.proc0_world
surf = vmec.boundary

boozer = Boozer(vmec)
boozer.bx.verbose = mpi.proc0_world

omni = PaperMappingOmnigenity(
        boozer      =   boozer,
        s           =   [1],
        A_dof       =   np.array([0.3]),
        B_dof       =   np.array([[0]]),
        C_dof       =   np.array([[0]]),
        helicity_m  =   0,
        helicity_n  =   1,
        nphi        =   191,
        nalpha      =   191,
        mpol        =   80,
        ntor        =   80,
    )
omni.fix_all()
prob = LeastSquaresProblem.from_tuples([
        (vmec.aspect, 6.5, 1e0),
        (vmec.iota_edge, 0.76,1e0),
        (omni.J,         0,   1e0),  
    ])
steps = [3,4,5,7,8,10,13]
for step in range(7):
    max_mode = step+1

    # VMEC's mpol & ntor will be 3, 4, 5:
    vmec.indata.mpol = steps[step]
    vmec.indata.ntor = vmec.indata.mpol
    # vmec.indata.niter_array[:2] = [6000,10000]

    # booz_xform's mpol & ntor will be 16, 24, 32:
    boozer.mpol = 32 + step * 8
    boozer.ntor = boozer.mpol


    # Define parameter space:
    surf.fix_all()
    surf.fixed_range(mmin=0, mmax=max_mode, 
                     nmin=-max_mode, nmax=max_mode, fixed=False)
    surf.fix("rc(0,0)")  # Major radius

    least_squares_mpi_solve(prob, mpi, grad=True,bounds=prob.bounds)

    # Preserve the output file from the last iteration, so it is not
    # deleted when vmec runs again:
    vmec.files_to_delete = []
    fo = omni.total()
    print('fo=',omni.total())
    np.savetxt('step_{}.text'.format(step),fo)
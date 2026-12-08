"""Objectives for targeting quasisymmetry."""

import warnings

import numpy as np

from desc.backend import jnp, vmap
from desc.compute import get_profiles, get_transforms
from desc.compute._omnigenity import (
    _omnigenity_mapping,
    _omnigenity_mapping_OOPS,
    _omnigenity_mapping_LandremanForm,
)
from desc.compute.utils import _compute as compute_fun
from desc.grid import Grid, LinearGrid
from desc.utils import Timer, errorif, warnif
from desc.vmec_utils import ptolemy_linear_transform

from .normalization import compute_scaling_factors
from .objective_funs import _Objective, collect_docs


class QuasisymmetryBoozer(_Objective):
    """Quasi-symmetry Boozer harmonics error.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Must be a LinearGrid with sym=False.
        Defaults to ``LinearGrid(M=M_booz, N=N_booz)``.
    helicity : tuple, optional
        Type of quasi-symmetry (M, N). Default = quasi-axisymmetry (1, 0).
    M_booz : int, optional
        Poloidal resolution of Boozer transformation. Default = 2 * eq.M.
    N_booz : int, optional
        Toroidal resolution of Boozer transformation. Default = 2 * eq.N.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _units = "(T)"
    _print_value_fmt = "Quasi-symmetry Boozer error: "
    _static_attrs = _Objective._static_attrs + ["_helicity"]

    def __init__(
        self,
        eq,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        helicity=(1, 0),
        M_booz=None,
        N_booz=None,
        name="QS Boozer",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        self.helicity = helicity
        self.M_booz = M_booz
        self.N_booz = N_booz
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

        self._print_value_fmt = "Quasi-symmetry ({},{}) Boozer error: ".format(
            self.helicity[0], self.helicity[1]
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        eq = self.things[0]
        M_booz = self.M_booz or 2 * eq.M
        N_booz = self.N_booz or 2 * eq.N

        if self._grid is None:
            grid = LinearGrid(M=2 * M_booz, N=2 * N_booz, NFP=eq.NFP, sym=False)
        else:
            grid = self._grid

        errorif(grid.sym, ValueError, "QuasisymmetryBoozer grid must be non-symmetric")
        warnif(
            grid.num_theta < 2 * eq.M,
            RuntimeWarning,
            "QuasisymmetryBoozer objective grid requires poloidal "
            "resolution for surface averages",
        )
        warnif(
            grid.num_zeta < 2 * eq.N,
            RuntimeWarning,
            "QuasisymmetryBoozer objective grid requires toroidal "
            "resolution for surface averages",
        )

        self._data_keys = ["|B|_mn_B"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(
            self._data_keys,
            obj=eq,
            grid=grid,
            M_booz=M_booz,
            N_booz=N_booz,
        )
        matrix, _, idx = ptolemy_linear_transform(
            transforms["B"].basis.modes,
            helicity=self.helicity,
            NFP=transforms["B"].basis.NFP,
        )

        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
            "matrix": matrix,
            "idx": idx,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        self._dim_f = idx.size * grid.num_rho

        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["B"]

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute quasi-symmetry Boozer harmonics error.

        Parameters
        ----------
        params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        f : ndarray
            Symmetry breaking harmonics of B (T).

        """
        if constants is None:
            constants = self.constants
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
        )
        B_mn = data["|B|_mn_B"].reshape((constants["transforms"]["grid"].num_rho, -1))
        B_mn = constants["matrix"] @ B_mn.T
        # output order = (rho, mn).flatten(), ie all the surfaces concatenated
        # one after the other
        return B_mn[constants["idx"]].T.flatten()

    @property
    def helicity(self):
        """tuple: Type of quasi-symmetry (M, N)."""
        return self._helicity

    @helicity.setter
    def helicity(self, helicity):
        assert (
            (len(helicity) == 2)
            and (int(helicity[0]) == helicity[0])
            and (int(helicity[1]) == helicity[1])
        )
        if hasattr(self, "_helicity") and self._helicity != helicity:
            self._built = False
            warnings.warn("Re-build objective after changing the helicity!")
        self._helicity = helicity
        if hasattr(self, "_print_value_fmt"):
            self._print_value_fmt = "Quasi-symmetry ({},{}) Boozer error: ".format(
                self.helicity[0], self.helicity[1]
            )


class QuasisymmetryTwoTerm(_Objective):
    """Quasi-symmetry two-term error.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``.
    helicity : tuple, optional
        Type of quasi-symmetry (M, N).

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _coordinates = "rtz"
    _units = "(T^3)"
    _print_value_fmt = "Quasi-symmetry two-term error: "

    def __init__(
        self,
        eq,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        helicity=(1, 0),
        name="QS two-term",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        self.helicity = helicity
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

        self._print_value_fmt = "Quasi-symmetry ({},{}) two-term error: ".format(
            self.helicity[0], self.helicity[1]
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        eq = self.things[0]
        if self._grid is None:
            grid = LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym)
        else:
            grid = self._grid

        warnif(
            (grid.num_theta * (1 + eq.sym)) < 2 * eq.M,
            RuntimeWarning,
            "QuasisymmetryTwoTerm objective grid requires poloidal "
            "resolution for surface averages",
        )
        warnif(
            grid.num_zeta < 2 * eq.N,
            RuntimeWarning,
            "QuasisymmetryTwoTerm objective grid requires toroidal "
            "resolution for surface averages",
        )

        self._dim_f = grid.num_nodes
        self._data_keys = ["f_C"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._data_keys, obj=eq, grid=grid)
        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
            "helicity": self.helicity,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["B"] ** 3

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute quasi-symmetry two-term errors.

        Parameters
        ----------
        params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        f : ndarray
            Quasi-symmetry flux function error at each node (T^3).

        """
        if constants is None:
            constants = self.constants
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
            helicity=constants["helicity"],
        )
        return data["f_C"]

    @property
    def helicity(self):
        """tuple: Type of quasi-symmetry (M, N)."""
        return self._helicity

    @helicity.setter
    def helicity(self, helicity):
        assert (
            (len(helicity) == 2)
            and (int(helicity[0]) == helicity[0])
            and (int(helicity[1]) == helicity[1])
        )
        if hasattr(self, "_helicity") and self._helicity != helicity:
            self._built = False
        self._helicity = helicity
        if hasattr(self, "_print_value_fmt"):
            self._print_value_fmt = "Quasi-symmetry ({},{}) error: ".format(
                self.helicity[0], self.helicity[1]
            )


class QuasisymmetryTripleProduct(_Objective):
    """Quasi-symmetry triple product error.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _coordinates = "rtz"
    _units = "(T^4/m^2)"
    _print_value_fmt = "Quasi-symmetry error: "

    def __init__(
        self,
        eq,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="QS triple product",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        eq = self.things[0]
        if self._grid is None:
            grid = LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym)
        else:
            grid = self._grid

        self._dim_f = grid.num_nodes
        self._data_keys = ["f_T"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._data_keys, obj=eq, grid=grid)
        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["B"] ** 4 / scales["a"] ** 2

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute quasi-symmetry triple product errors.

        Parameters
        ----------
        params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        f : ndarray
            Quasi-symmetry flux function error at each node (T^4/m^2).

        """
        if constants is None:
            constants = self.constants
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
        )
        return data["f_T"]


class Omnigenity(_Objective):
    """Omnigenity error.

    Errors are relative to a target field that is perfectly omnigenous,
    and are computed on a collocation grid in (ρ,η,α) coordinates.

    This objective assumes that the collocation point (θ=0,ζ=0) lies on the contour of
    maximum field strength ||B||=B_max.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium to be optimized to satisfy the Objective.
    field : OmnigenousField
        Omnigenous magnetic field to be optimized to satisfy the Objective.
    eq_grid : Grid, optional
        Collocation grid containing the nodes to evaluate at for equilibrium data.
        Defaults to a linearly space grid on the rho=1 surface.
        Must be without stellarator symmetry.
    field_grid : Grid, optional
        Collocation grid containing the nodes to evaluate at for omnigenous field data.
        The grid nodes are given in the usual (ρ,θ,ζ) coordinates (with θ ∈ [0, 2π),
        ζ ∈ [0, 2π/NFP)), but θ is mapped to η and ζ is mapped to α. Defaults to a
        linearly space grid on the rho=1 surface. Must be without stellarator symmetry.
    M_booz : int, optional
        Poloidal resolution of Boozer transformation. Default = 2 * eq.M.
    N_booz : int, optional
        Toroidal resolution of Boozer transformation. Default = 2 * eq.N.
    eta_weight : float, optional
        Magnitude of relative weight as a function of η:
        w(η) = (`eta_weight` + 1) / 2 + (`eta_weight` - 1) / 2 * cos(η)
        Default value of 1 weights all nodes equally.
    eq_fixed: bool, optional
        Whether the Equilibrium `eq` is fixed or not.
        If True, the equilibrium is fixed and its values are precomputed, which saves on
        computation time during optimization and only ``field`` is allowed to change.
        If False, the equilibrium is allowed to change during the optimization and its
        associated data are re-computed at every iteration (Default).
    field_fixed: bool, optional
        Whether the OmnigenousField `field` is fixed or not.
        If True, the field is fixed and its values are precomputed, which saves on
        computation time during optimization and only ``eq`` is allowed to change.
        If False, the field is allowed to change during the optimization and its
        associated data are re-computed at every iteration (Default).

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _static_attrs = _Objective._static_attrs + [
        "_eq_data_keys",
        "_eq_fixed",
        "_field_data_keys",
        "_field_fixed",
        "_helicity",
    ]

    _coordinates = "rtz"
    _units = "(T)"
    _print_value_fmt = "Omnigenity error: "

    def __init__(
        self,
        eq,
        field,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        eq_grid=None,
        field_grid=None,
        M_booz=None,
        N_booz=None,
        eta_weight=1,
        eq_fixed=False,
        field_fixed=False,
        name="omnigenity",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._eq = eq
        self._field = field
        self._eq_grid = eq_grid
        self._field_grid = field_grid
        self.helicity = field.helicity
        self.M_booz = M_booz
        self.N_booz = N_booz
        self.eta_weight = eta_weight
        self._eq_fixed = eq_fixed
        self._field_fixed = field_fixed
        if not eq_fixed and not field_fixed:
            things = [eq, field]
        elif eq_fixed and not field_fixed:
            things = [field]
        elif field_fixed and not eq_fixed:
            things = [eq]
        else:
            raise ValueError("Cannot fix both the eq and field.")
        super().__init__(
            things=things,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        if self._eq_fixed:
            eq = self._eq
            field = self.things[0]
        elif self._field_fixed:
            eq = self.things[0]
            field = self._field
        else:
            eq = self.things[0]
            field = self.things[1]

        M_booz = self.M_booz or 2 * eq.M
        N_booz = self.N_booz or 2 * eq.N

        # default grids
        if self._eq_grid is None and self._field_grid is not None:
            rho = self._field_grid.nodes[self._field_grid.unique_rho_idx, 0]
        elif self._eq_grid is not None and self._field_grid is None:
            rho = self._eq_grid.nodes[self._eq_grid.unique_rho_idx, 0]
        elif self._eq_grid is None and self._field_grid is None:
            rho = 1.0
        if self._eq_grid is None:
            eq_grid = LinearGrid(
                rho=rho, M=2 * M_booz, N=2 * N_booz, NFP=eq.NFP, sym=False
            )
        else:
            eq_grid = self._eq_grid
        if self._field_grid is None:
            field_grid = LinearGrid(
                rho=rho, theta=2 * field.M_B, N=2 * field.N_x, NFP=field.NFP, sym=False
            )
        else:
            field_grid = self._field_grid

        self._dim_f = field_grid.num_nodes
        self._eq_data_keys = ["|B|_mn_B"]
        self._field_data_keys = ["|B|", "theta_B", "zeta_B"]

        errorif(
            eq_grid.NFP != field_grid.NFP,
            msg="eq_grid and field_grid must have the same number of field periods",
        )
        errorif(eq_grid.sym, msg="eq_grid must not be symmetric")
        errorif(field_grid.sym, msg="field_grid must not be symmetric")
        field_rho = field_grid.nodes[field_grid.unique_rho_idx, 0]
        eq_rho = eq_grid.nodes[eq_grid.unique_rho_idx, 0]
        errorif(
            any(eq_rho != field_rho),
            msg="eq_grid and field_grid must be the same surface(s), "
            + f"eq_grid has surfaces {eq_rho}, "
            + f"field_grid has surfaces {field_rho}",
        )
        errorif(
            jnp.any(field.B_lm[: field.M_B] < 0),
            "|B| on axis must be positive! Check B_lm input.",
        )

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._eq_data_keys, obj=eq, grid=eq_grid)
        eq_transforms = get_transforms(
            self._eq_data_keys,
            obj=eq,
            grid=eq_grid,
            M_booz=M_booz,
            N_booz=N_booz,
        )
        field_transforms = get_transforms(
            self._field_data_keys,
            obj=field,
            grid=field_grid,
        )

        # compute returns points on the grid of the field (dim_f = field_grid.num_nodes)
        # so set quad_weights to the field grid
        # to avoid it being incorrectly set in the super build
        w = field_grid.weights
        w *= jnp.sqrt(field_grid.num_nodes)

        self._constants = {
            "eq_profiles": profiles,
            "eq_transforms": eq_transforms,
            "field_transforms": field_transforms,
            "quad_weights": w,
            "helicity": self.helicity,
        }

        if self._eq_fixed:
            # precompute the eq data since it is fixed during the optimization
            eq_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=self._eq.params_dict,
                transforms=self._constants["eq_transforms"],
                profiles=self._constants["eq_profiles"],
            )
            self._constants["eq_data"] = eq_data
        if self._field_fixed:
            # precompute the field data since it is fixed during the optimization
            field_data = compute_fun(
                "desc.magnetic_fields._core.OmnigenousField",
                self._field_data_keys,
                params=self._field.params_dict,
                transforms=self._constants["field_transforms"],
                profiles={},
                helicity=self._constants["helicity"],
            )
            self._constants["field_data"] = field_data

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            # average |B| on axis
            self._normalization = jnp.mean(field.B_lm[: field.M_B])

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params_1=None, params_2=None, constants=None):
        """Compute omnigenity errors.

        Parameters
        ----------
        params_1 : dict
            If eq_fixed=True, dictionary of field degrees of freedom,
            eg OmnigenousField.params_dict. Otherwise, dictionary of equilibrium degrees
            of freedom, eg Equilibrium.params_dict.
        params_2 : dict
            If eq_fixed=False and field_fixed=False, dictionary of field degrees of
            freedom, eg OmnigenousField.params_dict. Otherwise None.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        omnigenity_error : ndarray
            Omnigenity error at each node (T).

        """
        if constants is None:
            constants = self.constants

        # sort parameters
        if self._eq_fixed:
            field_params = params_1
        elif self._field_fixed:
            eq_params = params_1
        else:
            eq_params = params_1
            field_params = params_2

        eq_grid = constants["eq_transforms"]["grid"]
        field_grid = constants["field_transforms"]["grid"]

        # compute eq data
        if self._eq_fixed:
            eq_data = constants["eq_data"]
        else:
            eq_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=eq_params,
                transforms=constants["eq_transforms"],
                profiles=constants["eq_profiles"],
            )

        # compute field data
        if self._field_fixed:
            field_data = constants["field_data"]
            # update theta_B and zeta_B with new iota from the equilibrium
            M, N = constants["helicity"]
            iota = eq_data["iota"][eq_grid.unique_rho_idx]
            theta_B, zeta_B = _omnigenity_mapping(
                M,
                N,
                iota,
                field_data["alpha"],
                field_data["h"],
                field_grid,
            )
        else:
            field_data = compute_fun(
                "desc.magnetic_fields._core.OmnigenousField",
                self._field_data_keys,
                params=field_params,
                transforms=constants["field_transforms"],
                profiles={},
                helicity=constants["helicity"],
                iota=eq_data["iota"][eq_grid.unique_rho_idx],
            )
            theta_B = field_data["theta_B"]
            zeta_B = field_data["zeta_B"]

        # additional computations that cannot be part of the regular compute API

        def _compute_B_eta_alpha(theta_B, zeta_B, B_mn):
            nodes = jnp.vstack(
                (
                    jnp.zeros_like(theta_B),
                    theta_B,
                    zeta_B,
                )
            ).T
            B_eta_alpha = jnp.matmul(
                constants["eq_transforms"]["B"].basis.evaluate(nodes), B_mn
            )
            return B_eta_alpha

        theta_B = field_grid.meshgrid_reshape(theta_B, "rtz").reshape(
            (field_grid.num_rho, -1)
        )
        zeta_B = field_grid.meshgrid_reshape(zeta_B, "rtz").reshape(
            (field_grid.num_rho, -1)
        )
        B_mn = eq_data["|B|_mn_B"].reshape((eq_grid.num_rho, -1))
        B_eta_alpha = vmap(_compute_B_eta_alpha)(theta_B, zeta_B, B_mn)
        B_eta_alpha = B_eta_alpha.reshape(
            (field_grid.num_rho, field_grid.num_theta, field_grid.num_zeta)
        )
        B_eta_alpha = jnp.moveaxis(B_eta_alpha, 0, 1).flatten(order="F")
        omnigenity_error = B_eta_alpha - field_data["|B|"]
        weights = (self.eta_weight + 1) / 2 + (self.eta_weight - 1) / 2 * jnp.cos(
            field_data["eta"]
        )
        return omnigenity_error * weights


class Isodynamicity(_Objective):
    """Isodynamicity metric for cross field transport.

    Note: This is NOT the same as Quasi-isodynamicity (QI), which is a more general
    condition. This specifically penalizes the local cross field transport, rather than
    just the average.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _coordinates = "rtz"
    _units = "(dimensionless)"
    _print_value_fmt = "Isodynamicity error: "

    def __init__(
        self,
        eq,
        target=None,
        bounds=None,
        weight=1,
        normalize=False,
        normalize_target=False,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="Isodynamicity",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        eq = self.things[0]
        if self._grid is None:
            grid = LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym)
        else:
            grid = self._grid

        self._dim_f = grid.num_nodes
        self._data_keys = ["isodynamicity"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._data_keys, obj=eq, grid=grid)
        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute isodynamicity errors.

        Parameters
        ----------
        params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        f : ndarray
            Isodynamicity error at each node (~).

        """
        if constants is None:
            constants = self.constants
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
        )
        return data["isodynamicity"]


class OmnigenityHarmonics(_Objective):
    """Omnigenity harmonics error.

    Errors are relative to a target field contour that is perfectly omnigenous,
    and are computed on a collocation grid in (η,α) coordinates.

    This objective assumes that the collocation point (θ=0,ζ=0) lies on the contour of
    maximum field strength ||B||=B_max.

    Note: Only handles single magnetic surface.
    Parameters
    ----------
    eq : Equilibrium
        Equilibrium to be optimized to satisfy the Objective.
    field : OmnigenousField
        Omnigenous magnetic field to be optimized to satisfy the Objective.
    field_type : {'desc', 'oops', 'lcform'}, optional
        Type of omnigenous field. 'desc' uses DESC representation `OmnigenousField`, 'oops' uses OOPS
        representation `OmnigenousFieldOOPS`, and 'lcform' uses Landreman-type representation `OmnigenousFieldLCForm`.
        Default is 'desc'.
    eq_grid : Grid, optional
        Collocation grid containing the nodes to evaluate at for equilibrium data.
        Defaults to a linearly space grid on the rho=1 surface.
        Must be without stellarator symmetry.
    field_grid : Grid, optional
        Collocation grid containing the nodes to evaluate at for omnigenous field data.
        The grid nodes are given in the usual (ρ,θ,ζ) coordinates (with θ ∈ [0, 2π),
        ζ ∈ [0, 2π/NFP)), but θ is mapped to η and ζ is mapped to α. Defaults to a
        linearly space grid on the rho=1 surface. Must be without stellarator symmetry.
    M_booz : int, optional
        Poloidal resolution of Boozer transformation. Default = 2 * eq.M.
    N_booz : int, optional
        Toroidal resolution of Boozer transformation. Default = 2 * eq.N.
    M_harmonics : int, optional
        Poloidal resolution of Spectral width. Default = field.M.
    N_harmonics : int, optional
        Toroidal resolution of Spectral width. Default = field.N.
    eq_fixed: bool, optional
        Whether the Equilibrium `eq` is fixed or not.
        If True, the equilibrium is fixed and its values are precomputed, which saves on
        computation time during optimization and only ``field`` is allowed to change.
        If False, the equilibrium is allowed to change during the optimization and its
        associated data are re-computed at every iteration (Default).
    field_fixed: bool, optional
        Whether the OmnigenousField `field` is fixed or not.
        If True, the field is fixed and its values are precomputed, which saves on
        computation time during optimization and only ``eq`` is allowed to change.
        If False, the field is allowed to change during the optimization and its
        associated data are re-computed at every iteration (Default).

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _static_attrs = _Objective._static_attrs + [
        "_eq_data_keys",
        "_eq_fixed",
        "_field_data_keys",
        "_field_fixed",
        "_helicity",
        "M_booz",
        "N_booz",
        "M_harmonics",
        "N_harmonics",
        "_field_type",
        "_is_imag",
        "S_function",
        "D_function",
        "S_function_OOPS",
        "D_function_OOPS",
        "P_function_OOPS",
        "F_function_OOPS",
        "_stell_type_OOPS",
        "_xpoint_OOPS",
        "_fit_type_OOPS",
        "F_function_LCForm",
        "_stell_type_LCForm",
        "_xpoint_LCForm",
        "_fit_type_LCForm",
        "_alpha_fit_only",
    ]
    _coordinates = "rtz"
    _units = "~"
    _print_value_fmt = "Omnigenity error: "

    def __init__(
        self,
        eq,
        field,
        field_type="desc",
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        eq_grid=None,
        field_grid=None,
        M_booz=None,
        N_booz=None,
        M_harmonics=None,
        N_harmonics=None,
        eq_fixed=False,
        field_fixed=False,
        name="omnigenity_harmonics",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._eq = eq
        self._field = field
        self._field_type = field_type
        if self._field_type not in ["desc", "oops", "lcform"]:
            raise ValueError(
                "field_type must be 'desc', 'oops' or 'lcform', "
                f"got {self._field_type} instead."
            )

        self._eq_grid = eq_grid
        self._field_grid = field_grid
        self.helicity = field.helicity
        self.M_booz = M_booz
        self.N_booz = N_booz
        self.M_harmonics = M_harmonics
        self.N_harmonics = N_harmonics
        self.S_function = None
        self.D_function = None
        self.S_function_OOPS = None
        self.D_function_OOPS = None
        self.P_function_OOPS = None
        self.F_function_OOPS = None
        self.F_function_LCForm = None
        self._stell_type_OOPS = "QO"
        self._xpoint_OOPS = None
        self._fit_type_OOPS = "2D"
        self._stell_type_LCForm = "QO"
        self._xpoint_LCForm = None
        self._fit_type_LCForm = "2D"
        self._alpha_fit_only = False
        if self._field_type == "oops":
            self.S_function_OOPS = getattr(self._field, "_S_func_OOPS", None)
            self.D_function_OOPS = getattr(self._field, "_D_func_OOPS", None)
            self.P_function_OOPS = getattr(self._field, "_P_func_OOPS", None)
            self.F_function_OOPS = getattr(self._field, "_F_func_OOPS", None)
            self._stell_type_OOPS = getattr(self._field, "stell_type", "QO")
            self._xpoint_OOPS = getattr(self._field, "xpoint", None)
            self._fit_type_OOPS = getattr(self._field, "fit_type", "2D")
        if self._field_type == "lcform":
            self.S_function = getattr(self._field, "_S_func", None)
            self.D_function = getattr(self._field, "_D_func", None)
            self.F_function_LCForm = getattr(self._field, "_F_func", None)
            self._stell_type_LCForm = getattr(self._field, "stell_type", "QO")
            self._xpoint_LCForm = getattr(self._field, "xpoint", None)
            self._fit_type_LCForm = getattr(self._field, "fit_type", "2D")
            if self.S_function is not None and not callable(self.S_function):
                raise ValueError(
                    "field_type 'lcform' requires _S_func to be callable or None"
                )
            if self.D_function is not None and not callable(self.D_function):
                raise ValueError(
                    "field_type 'lcform' requires _D_func to be callable or None"
                )
            if self.F_function_LCForm is not None and not callable(
                self.F_function_LCForm
            ):
                raise ValueError(
                    "field_type 'lcform' requires _F_func to be callable or None"
                )

        self._eq_fixed = eq_fixed
        self._field_fixed = field_fixed
        if not eq_fixed and not field_fixed:
            things = [eq, field]
        elif eq_fixed and not field_fixed:
            things = [field]
        elif field_fixed and not eq_fixed:
            things = [eq]
        else:
            raise ValueError("Cannot fix both the eq and field.")
        super().__init__(
            things=things,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        if self._eq_fixed:
            eq = self._eq
            field = self.things[0]
        elif self._field_fixed:
            eq = self.things[0]
            field = self._field
        else:
            eq = self.things[0]
            field = self.things[1]

        M_booz = self.M_booz or 2 * eq.M
        N_booz = self.N_booz or 2 * eq.N

        # default grids
        if self._eq_grid is None and self._field_grid is not None:
            rho = self._field_grid.nodes[self._field_grid.unique_rho_idx, 0]
        elif self._eq_grid is not None and self._field_grid is None:
            rho = self._eq_grid.nodes[self._eq_grid.unique_rho_idx, 0]
        elif self._eq_grid is None and self._field_grid is None:
            rho = 1.0
        if self._eq_grid is None:
            eq_grid = LinearGrid(
                rho=rho, M=2 * M_booz, N=2 * N_booz, NFP=eq.NFP, sym=False
            )
        else:
            eq_grid = self._eq_grid
        if self._field_grid is None:
            field_grid = LinearGrid(
                rho=rho, M=2 * eq.M, N=2 * eq.N, NFP=field.NFP, sym=False
            )
        else:
            field_grid = self._field_grid

        M_harmonics = self.M_harmonics or field_grid.M
        N_harmonics = self.N_harmonics or field_grid.N

        self._eq_data_keys = ["|B|_mn_B"]

        if self._field_type == "desc":
            self._is_imag = True
            self._dim_f = 2 * M_harmonics * (2 * N_harmonics + 1)
            self._field_data_keys = ["|B|", "theta_B", "zeta_B"]
            errorif(
                jnp.any(field.B_lm[: field.M_B] < 0),
                "|B| on axis must be positive! Check B_lm input.",
            )
            if self._normalize:
                # average |B| on axis
                self._normalization = jnp.mean(field.B_lm[: field.M_B])
        elif self._field_type == "oops":
            self._is_imag = False
            self._dim_f = 1 * M_harmonics * (2 * N_harmonics + 1)
            self._field_data_keys = ["theta_B_OOPS", "zeta_B_OOPS", "|B|_OOPS"]
            if self._stell_type_OOPS == "QO":
                self._field_data_keys += ["S_list", "D_list"]
            elif self._stell_type_OOPS == "pwO":
                self._field_data_keys += ["S_list", "D_list", "P_list"]
            elif self._stell_type_OOPS == "PS":
                self._field_data_keys += ["F_list"]
        elif self._field_type == "lcform":
            if eq.sym == True:
                self._is_imag = False
                self._dim_f = 1 * M_harmonics * (2 * N_harmonics + 1)
            else:
                self._is_imag = True
                self._dim_f = 2 * M_harmonics * (2 * N_harmonics + 1)
                # self._dim_f = (2 * M_harmonics + 1) * (2 * N_harmonics + 1) + 1
            if self._normalize:
                scales = compute_scaling_factors(eq)
                self._normalization = scales["B"]
            self._field_data_keys = [
                "theta_B_LCForm",
                "zeta_B_LCForm",
                "|B|_LCForm",
            ]
            if self._stell_type_LCForm in ["QO", "pwO"]:
                self._field_data_keys += ["S_list", "D_list"]
            elif self._stell_type_LCForm == "PS":
                self._field_data_keys += ["F_list"]

        errorif(
            eq_grid.NFP != field_grid.NFP,
            msg="eq_grid and field_grid must have the same number of field periods",
        )
        errorif(eq_grid.sym, msg="eq_grid must not be symmetric")
        errorif(field_grid.sym, msg="field_grid must not be symmetric")
        field_rho = field_grid.nodes[field_grid.unique_rho_idx, 0]
        eq_rho = eq_grid.nodes[eq_grid.unique_rho_idx, 0]
        errorif(
            any(eq_rho != field_rho),
            msg="eq_grid and field_grid must be the same surface(s),Now only single surface "
            + f"eq_grid has surfaces {eq_rho}, "
            + f"field_grid has surfaces {field_rho}",
        )

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._eq_data_keys, obj=eq, grid=eq_grid)
        eq_transforms = get_transforms(
            self._eq_data_keys,
            obj=eq,
            grid=eq_grid,
            M_booz=M_booz,
            N_booz=N_booz,
        )
        field_transforms = get_transforms(
            self._field_data_keys,
            obj=field,
            grid=field_grid,
        )

        from desc.transform import Transform
        from desc.basis import DoubleFourierSeries

        fit_type = "2D"
        if self._field_type == "oops":
            fit_type = self._fit_type_OOPS
        elif self._field_type == "lcform":
            fit_type = self._fit_type_LCForm
        alpha_fit_only = fit_type == "1D" and self._field_type in ["oops", "lcform"]
        self._alpha_fit_only = alpha_fit_only
        is_pwO = (
            (self._field_type == "oops" and self._stell_type_OOPS == "pwO")
            or (self._field_type == "lcform" and self._stell_type_LCForm == "pwO")
        )

        def _eta_alpha_transform(grid, method="auto"):
            return Transform(
                grid,
                DoubleFourierSeries(
                    M=M_harmonics,
                    N=N_harmonics,
                    NFP=1,
                    sym="cos" if not self._is_imag else False,
                ),
                derivs=0,
                build=False,
                build_pinv=True,
                method=method,
            )

        if self._field_type == "desc" or (not alpha_fit_only and not is_pwO):
            grid_B = LinearGrid(
                theta=field_grid.num_theta,
                zeta=field_grid.num_zeta,
                NFP=1,
                sym=False,
            )
            field_transforms["|B|_eta_alpha"] = _eta_alpha_transform(grid_B)

        pwO_zeta_idx = None
        alpha_fit_theta_nodes = None
        if self._field_type == "oops" and self._stell_type_OOPS == "pwO":
            errorif(
                self._xpoint_OOPS is None or not (0 < self._xpoint_OOPS <= np.pi),
                msg="xpoint must satisfy 0 < xpoint <= pi for stell_type='pwO'.",
            )
            eta_nodes = (
                np.asarray(field_grid.nodes[field_grid.unique_zeta_idx, 2])
                * field_grid.NFP
                - np.pi
            )
            pwO_zeta_idx = np.nonzero(
                np.abs(eta_nodes) <= self._xpoint_OOPS + 10 * np.finfo(float).eps
            )[0]
            errorif(
                pwO_zeta_idx.size == 0,
                msg="No field_grid eta nodes lie inside [-xpoint, xpoint].",
            )
            theta_nodes = np.asarray(
                field_grid.nodes[field_grid.unique_poloidal_idx, 1]
            )
            if alpha_fit_only:
                alpha_fit_theta_nodes = theta_nodes
            else:
                zeta_nodes = eta_nodes[pwO_zeta_idx] + np.pi
                theta2d, zeta2d = np.meshgrid(theta_nodes, zeta_nodes, indexing="ij")
                grid_B_pwO = Grid(
                    np.vstack(
                        (
                            np.zeros(theta2d.size),
                            theta2d.flatten(order="F"),
                            zeta2d.flatten(order="F"),
                        )
                    ).T,
                    NFP=1,
                    sort=False,
                    is_meshgrid=True,
                )
                field_transforms["|B|_eta_alpha_pwO"] = _eta_alpha_transform(
                    grid_B_pwO, method="direct1"
                )
        if self._field_type == "lcform" and self._stell_type_LCForm == "pwO":
            errorif(
                self._xpoint_LCForm is None
                or not (0 < self._xpoint_LCForm < np.pi),
                msg="xpoint must satisfy 0 < xpoint < pi for LCForm stell_type='pwO'.",
            )
            eta_nodes = (
                np.asarray(field_grid.nodes[field_grid.unique_zeta_idx, 2])
                * field_grid.NFP
            )
            pwO_zeta_idx = np.nonzero(
                (eta_nodes >= self._xpoint_LCForm - 10 * np.finfo(float).eps)
                & (
                    eta_nodes
                    <= 2 * np.pi - self._xpoint_LCForm + 10 * np.finfo(float).eps
                )
            )[0]
            errorif(
                pwO_zeta_idx.size == 0,
                msg="No field_grid eta nodes lie inside [xpoint, 2*pi - xpoint].",
            )
            theta_nodes = np.asarray(
                field_grid.nodes[field_grid.unique_poloidal_idx, 1]
            )
            if alpha_fit_only:
                alpha_fit_theta_nodes = theta_nodes
            else:
                zeta_nodes = eta_nodes[pwO_zeta_idx]
                theta2d, zeta2d = np.meshgrid(theta_nodes, zeta_nodes, indexing="ij")
                grid_B_pwO = Grid(
                    np.vstack(
                        (
                            np.zeros(theta2d.size),
                            theta2d.flatten(order="F"),
                            zeta2d.flatten(order="F"),
                        )
                    ).T,
                    NFP=1,
                    sort=False,
                    is_meshgrid=True,
                )
                field_transforms["|B|_eta_alpha_pwO"] = _eta_alpha_transform(
                    grid_B_pwO, method="direct1"
                )

        if alpha_fit_only:
            if alpha_fit_theta_nodes is None:
                alpha_fit_theta_nodes = np.asarray(
                    field_grid.nodes[field_grid.unique_poloidal_idx, 1]
                )
            num_zeta_fit = (
                field_grid.num_zeta if pwO_zeta_idx is None else pwO_zeta_idx.size
            )
            self._dim_f = 2 * M_harmonics * num_zeta_fit

        w = jnp.ones(self._dim_f)

        self._constants = {
            "eq_profiles": profiles,
            "eq_transforms": eq_transforms,
            "field_transforms": field_transforms,
            "quad_weights": w,
            "helicity": self.helicity,
            "pwO_zeta_idx": (
                None if pwO_zeta_idx is None else jnp.asarray(pwO_zeta_idx)
            ),
            "alpha_fit_theta_nodes": (
                None
                if alpha_fit_theta_nodes is None
                else jnp.asarray(alpha_fit_theta_nodes)
            ),
            "alpha_fit_modes": (
                None if not alpha_fit_only else jnp.arange(1, M_harmonics + 1)
            ),
        }

        if self._eq_fixed:
            # precompute the eq data since it is fixed during the optimization
            eq_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=self._eq.params_dict,
                transforms=self._constants["eq_transforms"],
                profiles=self._constants["eq_profiles"],
            )
            self._constants["eq_data"] = eq_data
        if self._field_fixed:
            S_func = (
                self.S_function_OOPS
                if self._field_type == "oops"
                else self.S_function
            )
            D_func = (
                self.D_function_OOPS
                if self._field_type == "oops"
                else self.D_function
            )
            P_func = self.P_function_OOPS if self._field_type == "oops" else None
            F_func = self.F_function_OOPS if self._field_type == "oops" else None
            if self._field_type == "lcform":
                F_func = self.F_function_LCForm
            field_stell_type = self._stell_type_OOPS
            field_xpoint = self._xpoint_OOPS
            if self._field_type == "lcform":
                field_stell_type = self._stell_type_LCForm
                field_xpoint = self._xpoint_LCForm
            field_params = self._field.params_dict
            if self._field_type == "oops":
                field_params = self._field._params_with_placeholders(field_params)
            if self._field_type == "lcform":
                field_params = self._field._params_with_placeholders(field_params)
            field_data = compute_fun(
                self._field,
                self._field_data_keys,
                params=field_params,
                transforms=self._constants["field_transforms"],
                profiles={},
                helicity=self._constants["helicity"],
                S_func=S_func,
                D_func=D_func,
                P_func=P_func,
                F_func=F_func,
                stell_type=field_stell_type,
                xpoint=field_xpoint,
            )
            self._constants["field_data"] = field_data

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params_1=None, params_2=None, constants=None):
        """Compute omnigenity errors.

        Parameters
        ----------
        params_1 : dict
            If eq_fixed=True, dictionary of field degrees of freedom,
            eg OmnigenousField.params_dict. Otherwise, dictionary of equilibrium degrees
            of freedom, eg Equilibrium.params_dict.
        params_2 : dict
            If eq_fixed=False and field_fixed=False, dictionary of field degrees of
            freedom, eg OmnigenousField.params_dict. Otherwise None.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants

        Returns
        -------
        omnigenity_error : ndarray
            Omnigenity error at each node (T).

        """
        if constants is None:
            constants = self.constants

        # sort parameters
        if self._eq_fixed:
            field_params = params_1
        elif self._field_fixed:
            eq_params = params_1
        else:
            eq_params = params_1
            field_params = params_2

        eq_grid = constants["eq_transforms"]["grid"]
        field_grid = constants["field_transforms"]["grid"]

        # compute eq data
        if self._eq_fixed:
            eq_data = constants["eq_data"]
        else:
            eq_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=eq_params,
                transforms=constants["eq_transforms"],
                profiles=constants["eq_profiles"],
            )

        # compute field data
        if self._field_type == "desc":
            if self._field_fixed:
                field_data = constants["field_data"]
                # update theta_B and zeta_B with new iota from the equilibrium
                M, N = constants["helicity"]
                iota = eq_data["iota"][eq_grid.unique_rho_idx]
                theta_B, zeta_B = _omnigenity_mapping(
                    M,
                    N,
                    iota,
                    field_data["alpha"],
                    field_data["h"],
                    field_grid,
                )
            else:
                field_data = compute_fun(
                    "desc.magnetic_fields._core.OmnigenousField",
                    self._field_data_keys,
                    params=field_params,
                    transforms=constants["field_transforms"],
                    profiles={},
                    helicity=constants["helicity"],
                    iota=eq_data["iota"][eq_grid.unique_rho_idx],
                )
                theta_B = field_data["theta_B"]
                zeta_B = field_data["zeta_B"]
        elif self._field_type == "oops":
            if self._field_fixed:
                field_data = constants["field_data"]
                # update theta_B and zeta_B with new iota from the equilibrium
                M, N = constants["helicity"]
                iota = eq_data["iota"][eq_grid.unique_rho_idx]
                theta_B, zeta_B = _omnigenity_mapping_OOPS(
                    M,
                    N,
                    iota,
                    field_data.get("S_list", jnp.zeros(1)),
                    field_data.get("D_list", jnp.zeros(1)),
                    field_grid,
                    self.S_function_OOPS,
                    self.D_function_OOPS,
                    field_data.get("P_list", jnp.zeros(1)),
                    self.P_function_OOPS,
                    self._stell_type_OOPS,
                    self._xpoint_OOPS,
                    field_data.get("F_list", jnp.zeros(1)),
                    self.F_function_OOPS,
                )
            else:
                field_params = self._field._params_with_placeholders(field_params)
                field_data = compute_fun(
                    "desc.magnetic_fields._core.OmnigenousFieldOOPS",
                    self._field_data_keys,
                    params=field_params,
                    transforms=constants["field_transforms"],
                    profiles={},
                    helicity=constants["helicity"],
                    iota=eq_data["iota"][eq_grid.unique_rho_idx],
                    S_func=self.S_function_OOPS,
                    D_func=self.D_function_OOPS,
                    P_func=self.P_function_OOPS,
                    F_func=self.F_function_OOPS,
                    stell_type=self._stell_type_OOPS,
                    xpoint=self._xpoint_OOPS,
                )
                theta_B = field_data["theta_B_OOPS"]
                zeta_B = field_data["zeta_B_OOPS"]
        if self._field_type == "lcform":
            if self._field_fixed:
                field_data = constants["field_data"]
                # update theta_B and zeta_B with new iota from the equilibrium
                M, N = constants["helicity"]
                iota = eq_data["iota"][eq_grid.unique_rho_idx]
                theta_B, zeta_B = _omnigenity_mapping_LandremanForm(
                    M,
                    N,
                    iota,
                    field_data.get("S_list", jnp.zeros(1)),
                    field_data.get("D_list", jnp.zeros(1)),
                    self.S_function,
                    self.D_function,
                    field_grid,
                    self._stell_type_LCForm,
                    self._xpoint_LCForm,
                    field_data.get("F_list", jnp.zeros(1)),
                    self.F_function_LCForm,
                )
            else:
                field_params = self._field._params_with_placeholders(field_params)
                field_data = compute_fun(
                    "desc.magnetic_fields._core.OmnigenousFieldLCForm",
                    self._field_data_keys,
                    params=field_params,
                    transforms=constants["field_transforms"],
                    profiles={},
                    helicity=constants["helicity"],
                    iota=eq_data["iota"][eq_grid.unique_rho_idx],
                    S_func=self.S_function,
                    D_func=self.D_function,
                    F_func=self.F_function_LCForm,
                    stell_type=self._stell_type_LCForm,
                    xpoint=self._xpoint_LCForm,
                )
                theta_B = field_data["theta_B_LCForm"]
                zeta_B = field_data["zeta_B_LCForm"]

        # additional computations that cannot be part of the regular compute API
        def _compute_B_eta_alpha(theta_B, zeta_B, B_mn):
            nodes = jnp.vstack(
                (
                    jnp.zeros_like(theta_B),
                    theta_B,
                    zeta_B,
                )
            ).T
            B_eta_alpha = jnp.matmul(
                constants["eq_transforms"]["B"].basis.evaluate(nodes), B_mn
            )
            return B_eta_alpha

        theta_B = field_grid.meshgrid_reshape(theta_B, "rtz")
        zeta_B = field_grid.meshgrid_reshape(zeta_B, "rtz")
        B_transform_key = "|B|_eta_alpha"
        num_zeta_fit = field_grid.num_zeta
        if (
            (self._field_type == "oops" and self._stell_type_OOPS == "pwO")
            or (self._field_type == "lcform" and self._stell_type_LCForm == "pwO")
        ):
            pwO_zeta_idx = constants["pwO_zeta_idx"]
            theta_B = jnp.take(theta_B, pwO_zeta_idx, axis=2)
            zeta_B = jnp.take(zeta_B, pwO_zeta_idx, axis=2)
            B_transform_key = "|B|_eta_alpha_pwO"
            num_zeta_fit = pwO_zeta_idx.size
        theta_B = theta_B.reshape((field_grid.num_rho, -1))
        zeta_B = zeta_B.reshape((field_grid.num_rho, -1))
        B_mn = eq_data["|B|_mn_B"].reshape((eq_grid.num_rho, -1))
        B_eta_alpha = vmap(_compute_B_eta_alpha)(theta_B, zeta_B, B_mn)

        B_eta_alpha = B_eta_alpha.reshape(
            (field_grid.num_rho, field_grid.num_theta, num_zeta_fit)
        )

        if self._alpha_fit_only:
            B_eta_alpha = B_eta_alpha[-1]
            theta_nodes = constants["alpha_fit_theta_nodes"]
            alpha_modes = constants["alpha_fit_modes"]
            cos_basis = jnp.cos(theta_nodes[:, None] * alpha_modes[None, :])
            sin_basis = jnp.sin(theta_nodes[:, None] * alpha_modes[None, :])
            eta_weight = 1 / jnp.sqrt(
                jnp.asarray(num_zeta_fit, dtype=B_eta_alpha.dtype)
            )
            alpha_weight = 2 / field_grid.num_theta
            B_cos_m = alpha_weight * eta_weight * jnp.matmul(
                cos_basis.T, B_eta_alpha
            )
            B_sin_m = alpha_weight * eta_weight * jnp.matmul(
                sin_basis.T, B_eta_alpha
            )
            return jnp.concatenate(
                (B_cos_m.flatten(order="F"), B_sin_m.flatten(order="F"))
            )

        if self._field_type == "desc":
            B_eta_alpha = B_eta_alpha[-1].T.flatten(order="F")
        elif self._field_type == "oops" or self._field_type == "lcform":
            B_eta_alpha = B_eta_alpha[-1].flatten(order="F")

        B_transform = constants["field_transforms"][B_transform_key]
        B_ea_mn = B_transform.fit(B_eta_alpha)

        modes_index_xm_non_zero = B_transform.basis.modes[:, 1] != 0
        B_ea_mn_non_zero = B_ea_mn[modes_index_xm_non_zero]
        return B_ea_mn_non_zero

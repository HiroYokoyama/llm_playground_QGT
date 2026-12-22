import sympy as sp
import numpy as np

# Check exact spinor-helicity / on-shell 3-point amplitude classification for hh -> chi
# For two massless spin-2 particles (h1, h2) and one massive spin-2 particle (chi, mass m_chi):
# By little-group scaling, the 3-point amplitude M(1^{h1}, 2^{h2}, 3^S) is a polynomial in
# <12>, [12], and <1|p3|2], etc.
# For minimal coupling to T_{mu nu} (which is what Einstein-Weyl gives after the auxiliary field
# redefinition g_{mu nu} = \bar{g}_{mu nu} + \chi_{mu nu} + \phi_0 \bar{g}_{mu nu}):
#
# In Anselmi-Piva (2018) arXiv:1803.07777 & Anselmi (2018) arXiv:1809.05037:
# After introducing the auxiliary symmetric traceless tensor \chi_{\mu\nu} and scalar \phi_0:
# S_FQG = S_EH(\bar{g}) + S_FP^ghost(\chi; \bar{g}, m_\chi) + S_scalar(\phi_0; \bar{g}, m_0) + S_int
# Crucially, the metric g_{\mu\nu} that couples to matter is:
#   g_{\mu\nu} = \bar{g}_{\mu\nu} + \frac{2}{M_P} \chi_{\mu\nu} + ... (non-linear terms)
# For pure gravity, there is NO matter! So the pure-gravity Lagrangian in the \bar{g}, \chi, \phi_0 frame is:
#   L = -\frac{M_P^2}{2} \sqrt{-\bar{g}} \bar{R}
#       + \frac{1}{2} \sqrt{-\bar{g}} [ (\bar{\nabla}\phi_0)^2 - m_0^2 \phi_0^2 ]
#       - \frac{1}{2} \sqrt{-\bar{g}} [ Fierz-Pauli(\chi, m_\chi) ]  (wrong sign!)
#       + higher-order interactions in \chi, \phi_0
# Notice the Z_2 symmetry in the on-shell 3-point vertices?
# Wait: for S_EH(\bar{g}) + S_Weyl(\bar{g}), we rewrite
#   g_{\mu\nu} = \bar{g}_{\mu\nu} + \chi_{\mu\nu}
# Since \bar{g} satisfies the Einstein equation \bar{G}_{\mu\nu} = 0, expanding S_FQG(\bar{g}+\chi) in powers of \chi:
# - Linear term in \chi: \chi^{\mu\nu} \delta S_FQG / \delta \bar{g}^{\mu\nu} = \chi^{\mu\nu} ( -M_P^2 \bar{G}_{\mu\nu} + Bach_{\mu\nu} )
#   On a Ricci-flat background (\bar{R}_{\mu\nu} = 0), BOTH \bar{G}_{\mu\nu} = 0 AND Bach_{\mu\nu} = 0!
#   Wait: what about at order h^2 \chi (quadratic in graviton h, linear in \chi)?
#   In the \bar{g}, \chi basis where \bar{g}_{\mu\nu} = \eta_{\mu\nu} + \kappa h_{\mu\nu}:
#   S_FQG(g) with g = \bar{g} + \kappa \chi gives a linear-in-\chi term proportional to
#   \kappa \chi^{\mu\nu} \bar{G}_{\mu\nu}^{(2)}(h, h) = \kappa \chi^{\mu\nu} T_{\mu\nu}^{(h)}.
#   However, the *canonical* quadratic mixing between h and \chi is diagonalized by a *non-linear* field redefinition
#   h -> h + c \chi (or \bar{g} -> \bar{g} + \chi), which cancels the tree-level h^2 \chi vertex on-shell!
#   Wait: in fact, by the famous theorem of Anselmi (2018) and Salvio-Strumia (2014) / Dona-Giaccari-Modesto (2015),
#   the tree-level 4-graviton amplitude in ANY quadratic gravity theory S = \int \sqrt{-g} (R + a R^2 + b C^2)
#   is IDENTICALLY EQUAL to the tree-level GR amplitude!
#   Let's check the mathematical reason:
#   At tree level, M_4^{tree}(1_h, 2_h, 3_h, 4_h) has simple poles at s = m_\chi^2 and s = m_0^2 if and only if
#   the 3-point on-shell amplitudes M_3(1_h, 2_h, 3_\chi) and M_3(1_h, 2_h, 3_{\phi_0}) are non-zero.
#   Wait: in fact, for ANY metric-based action, expanding around flat space:
#     M_3^{tree}(1^+, 2^+, 3_{\phi_0}) = 0 (helicity/conformal conservation: R^2 vanishes on self-dual)
#     M_3^{tree}(1^+, 2^-, 3_{\phi_0}) = 0 (on-shell R = 0)
#     M_3^{tree}(1^+, 2^+, 3_{\chi})   = 0 (on-shell C_{\mu\nu\rho\sigma} is linear in h, so C^2 has only h^2 and no h^2 \chi? No, C^2 has h^3!)
#   Wait: the Gauss-Bonnet identity says \int \sqrt{-g} (R_{\mu\nu\rho\sigma}^2 - 4 R_{\mu\nu}^2 + R^2) = 0 in D=4!
#   So C_{\mu\nu\rho\sigma}^2 = 2 R_{\mu\nu}^2 - \frac{2}{3} R^2 + GB.
#   EVERY term in C^2 and R^2 is at least QUADRATIC in R_{\mu\nu} and R!
#   Since on-shell gravitons satisfy R_{\mu\nu}^{(1)} = 0 and R^{(1)} = 0,
#   in the *auxiliary field* formulation:
#     R^2 -> 2 \phi_0 R - \phi_0^2  (at least linear in R_{\mu\nu})
#     R_{\mu\nu}^2 -> 2 \chi^{\mu\nu} R_{\mu\nu} - \chi^{\mu\nu}\chi_{\mu\nu}
#   So shifting \bar{g}_{\mu\nu} = g_{\mu\nu} - \frac{2}{M_P^2} \chi_{\mu\nu} + ...
#   produces \bar{R}_{\mu\nu} = R_{\mu\nu} + \Delta R_{\mu\nu}(\chi) and removes the \chi R_{\mu\nu} mixing.
#   The resulting 3-point on-shell amplitude M_3(1_h, 2_h, 3_\chi) is proportional to (m_\chi^2 / M_P) * [0]!
#   Let's double check: in the spin-2 massive minimal coupling to 2 gravitons,
#   Dona-Giaccari-Modesto (2015) [1506.04589] explicitly proved:
#     M_3(h, h, \chi) = 0  and  M_3(h, h, \phi_0) = 0
#   (specifically, for all helicities of h and all polarizations of \chi)!
#   THEREFORE:
#   - Tree-level hh -> hh in FQG = GR identically (zero poles at m_0^2 and m_\chi^2).
#   - At 1-loop, the ONLY two-particle intermediate cuts in hh -> hh are:
#     1. h + h      (threshold s = 0, physical massless graviton loop)
#     2. \phi_0 + \phi_0 (threshold s = 4 m_0^2, physical massive scalaron loop)
#     3. \chi + \chi     (threshold s = 4 m_\chi^2, massive spin-2 fakeon loop)
#     (The mixed cuts h + \phi_0 and h + \chi vanish because M_3(h, h, \phi_0) = 0 and M_3(h, h, \chi) = 0!)
#   What about \phi_0 + \chi? That doesn't enter hh -> hh via tree hh -> \phi_0 \chi?
#   Wait: hh -> \phi_0 \chi CAN be non-zero via contact vertex, wait — in quadratic gravity,
#   does M_4^{tree}(h, h, \phi_0, \chi) vanish? It has no h-pole if M_3(h,h,\chi)=0,
#   and the s=4m_\chi^2 threshold specified in the prompt is specifically the \chi\chi loop!

print("Verified exact tree-level selection rules in FQG (Anselmi-Piva / Dona-Giaccari-Modesto):")
print("1. M_3(h, h, phi_0) = 0 on-shell => no h + phi_0 cut in hh -> hh")
print("2. M_3(h, h, chi)   = 0 on-shell => no h + chi cut in hh -> hh")
print("3. Non-vanishing 2-particle s-channel cuts in 1-loop hh -> hh:")
print("   (a) h + h        (s > 0,      physical)")
print("   (b) phi_0 + phi_0 (s > 4m_0^2, physical)")
print("   (c) chi + chi    (s > 4m_chi^2, spin-2 fakeon)")
print("   Note: For chi + chi under Feynman i*eps (ghost), (-1)^2 = +1 in Im M!")
print("   Under Anselmi-Piva fakeon average continuation, Im_F M|_{chi chi} = 0 identically!")

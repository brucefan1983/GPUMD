# EAM potential files

## Zhou potentials

The last parameter for each element sets its cutoff. GPUMD uses the largest cutoff for all elements.

| File | Elements | Cutoff in file (Å) |
| --- | --- | ---: |
| [Cu_Zhou_2004.txt](Cu_Zhou_2004.txt) | Cu | 5.0 |
| [eam_zhou_2004_Cu.txt](eam_zhou_2004_Cu.txt) | Cu | 6.5 |
| [eam_zhou_2004_CuFeNi.txt](eam_zhou_2004_CuFeNi.txt) | Cu Fe Ni | 6.5 |
| [eam_zhou_2004_AlCoCuFeNi.txt](eam_zhou_2004_AlCoCuFeNi.txt) | Al Co Cu Fe Ni | 6.5 |
| [eam_zhou_2004_CoCrNi.txt](eam_zhou_2004_CoCrNi.txt) | Co Cr Ni | 6.5 |
| [eam_zhou_2004_18Elements_unified.txt](eam_zhou_2004_18Elements_unified.txt) | All 18 elements | 6.0 |

Use [eam_zhou_2004_18Elements.txt](eam_zhou_2004_18Elements.txt) as a parameter table to prepare files for other element combinations.
Each row lists the element and its 21 parameters, including a cutoff of 6.5 Å.

## Other EAM potentials

- [Cu_Dai_2006.txt](Cu_Dai_2006.txt) — analytical Dai potential for Cu.
- [CuNi.eam.alloy](CuNi.eam.alloy) — tabulated Cu–Ni potential based on Zhou parameters.

See the [EAM file formats](../../doc/gpumd/input_parameters/potential_eam.rst).

## References

- Zhou form and parameters: X. W. Zhou et al., Phys. Rev. B **69**, 144113 (2004). [DOI](https://doi.org/10.1103/PhysRevB.69.144113).
- Dai form and parameters: X. D. Dai et al., Journal of Physics: Condensed Matter **18**, 4527 (2006). [DOI](https://doi.org/10.1088/0953-8984/18/19/008).
- Cr parameters: G. Anand, R. Goodall, and C. L. Freeman, Scripta Materialia **124**, 90–94 (2016). [DOI](https://doi.org/10.1016/j.scriptamat.2016.07.001).
- V parameters: S. Zhao et al., Acta Materialia **219**, 117233 (2021). [DOI](https://doi.org/10.1016/j.actamat.2021.117233).

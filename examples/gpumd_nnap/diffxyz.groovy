import jse.atom.data.DumpXYZ
import jse.code.IO
import jse.math.matrix.IMatrix
import jsex.nnap.NNAP

def pot = new NNAP('../../potentials/nnap/Cu.json')
def data = DumpXYZ.read('dump.xyz').last()

double eng = (double)data.parameter('energy')
def force = (IMatrix)data.property('forces')
def stress = IO.Text.str2data((String)data.parameter('virial'))
stress.div2this(data.volume())
stress.negative2this()

pot.setData(data).calculate()
double engStd = pot.energy()
def (fx, fy, fz) = pot.forces()
def (sxx, syy, szz, sxy, sxz, syz) = pot.stress()

println("energy diff: ${engStd-eng}")
println("force diff: [${(fx-force.col(0)).abs().mean()}, ${(fy-force.col(1)).abs().mean()}, ${(fz-force.col(2)).abs().mean()}]")
println("stress diff: [${sxx-stress[0]}, ${syy-stress[4]}, ${szz-stress[8]}, ${sxy-stress[1]}, ${sxz-stress[2]}, ${syz-stress[5]}]")



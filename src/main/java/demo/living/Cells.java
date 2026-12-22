package demo.living;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Conv2d;
import ai.beestream.jitnn.nn.Module;

/**
 * The rule that every cell follows. A cell is 16 numbers: red, green, blue, how alive it is, and 12 that mean nothing to us.
 * It sees only itself and its eight neighbours, and all cells follow the same rule: a neural cellular automaton.
 */
final class Cells extends Module {

    static final int STATE = 16;
    static final int ALIVE = 3; // the number that says how alive a cell is
    private static final int HIDDEN = 256;
    private static final Tensor HALF = Tensor.full(0.5f, 1, 1, 1, 1);
    private static final Tensor TENTH = Tensor.full(0.1f, 1, 1, 1, 1);

    private final Conv2d look = new Conv2d(STATE, 3 * STATE, 3, 1, 1, 1, STATE, false, 1); // fixed, not learned
    // tag::rule[]
    private final Conv2d think = child(new Conv2d(3 * STATE, HIDDEN, 1, 1, 0, 2));
    private final Conv2d become;
    private final Conv2d change = child(new Conv2d(HIDDEN, STATE, 1, 1, 0, 4));

    /**
     * One step of the world.
     *
     * @param cells worlds x 16 x height x width
     * @param kinds worlds x creatures x height x width: 1 for the creature that a cell shall be part of
     * @param dice another seed for every step
     */
    Tensor step(Tensor cells, Tensor kinds, Tensor dice) {
        Tensor before = alive(cells);
        Tensor thought = think.forward(look.forward(cells)).add(become.forward(kinds)).relu();
        Tensor awake = Tensor.uniform(dice, 0, 1, cells.dim(0), 1, cells.dim(2), cells.dim(3)).lt(HALF); // no clock: half of the cells sit out
        Tensor next = cells.add(change.forward(thought).mul(awake));
        return next.mul(before).mul(alive(next)); // a cell with nobody alive around it is empty
    }

    private static Tensor alive(Tensor cells) {
        return F.maxPool2d(cells.narrow(1, ALIVE, 1).detach(), 3, 1, 1).gt(TENTH);
    }
    // end::rule[]

    Cells(int creatures) {
        become = child(new Conv2d(creatures, HIDDEN, 1, 1, 0, 1, 1, false, 3));
        // what a cell shall become must not drown what it sees
        become.weight().copyFrom(Tensor.uniform(3, -0.03f, 0.03f, HIDDEN * creatures).toFloatArray());
        think.bias().copyFrom(new float[HIDDEN]);
        change.weight().copyFrom(new float[HIDDEN * STATE]); // starts by changing nothing
        change.bias().copyFrom(new float[STATE]);
        // each cell sees each number as it is, and how it slopes from left to right and from top to bottom
        float[][] eyes = {{0, 0, 0, 0, 1, 0, 0, 0, 0}, {-1, 0, 1, -2, 0, 2, -1, 0, 1}, {-1, -2, -1, 0, 0, 0, 1, 2, 1}};
        var weights = new float[3 * STATE * 9];
        for (int i = 0; i < 3 * STATE; i++) {
            for (int k = 0; k < 9; k++) {
                weights[i * 9 + k] = eyes[i % 3][k] / (i % 3 == 0 ? 1 : 8);
            }
        }
        look.weight().copyFrom(weights);
        look.weight().requiresGrad(false);
    }

    @Override
    public Tensor forward(Tensor x) {
        throw new UnsupportedOperationException("needs the kinds and the dice too");
    }

    @Override
    public void close() {
        look.close();
        super.close();
    }
}

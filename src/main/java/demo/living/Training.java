package demo.living;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.SplittableRandom;

import javax.imageio.ImageIO;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.StateDict;
import ai.beestream.jitnn.nn.optim.Adam;
import ai.beestream.jitnn.nn.optim.LRScheduler;

/** Teaches the cells to grow the creatures, on the GPU. Not needed to run the demo. */
final class Training {

    static final int SIDE = 64;
    static final int SIZE = 44; // of a creature
    private static final int TOGETHER = 8; // steps
    private static final int LIVES = 32; // worlds kept for each creature
    private static final int WORLD = Cells.STATE * SIDE * SIDE;
    private static final int KINDS = Creatures.NAMES.size();

    private Training() {
    }

    static void run(int steps, int length, Path result) throws Exception {
        var random = new SplittableRandom(42);
        var cells = new Cells(KINDS);
        var weights = cells.parameters();
        var optimizer = new Adam(weights, 2e-3f);
        var rate = LRScheduler.warmupCosine(optimizer, Math.min(200, steps / 10), steps, 0.03f);
        System.out.printf("%,d parameters, %,d steps of %d%n", cells.parameterCount(), steps, length);

        var goal = new float[KINDS * 4 * SIDE * SIDE];
        var kinds = new float[KINDS * KINDS * SIDE * SIDE];
        var lives = new float[KINDS][LIVES][];
        for (int kind = 0; kind < KINDS; kind++) {
            System.arraycopy(Creatures.picture(Creatures.NAMES.get(kind), SIDE, SIZE), 0, goal, kind * 4 * SIDE * SIDE, 4 * SIDE * SIDE);
            java.util.Arrays.fill(kinds, (kind * KINDS + kind) * SIDE * SIDE, (kind * KINDS + kind + 1) * SIDE * SIDE, 1);
            for (int i = 0; i < LIVES; i++) {
                lives[kind][i] = seed();
            }
        }
        double sum = 0;
        long start = System.nanoTime();
        for (int step = 1; step <= steps; step++) {
            var worlds = new float[KINDS * WORLD];
            var chosen = new int[KINDS];
            for (int kind = 0; kind < KINDS; kind++) {
                chosen[kind] = random.nextInt(LIVES);
                float[] life = lives[kind][chosen[kind]].clone();
                double luck = random.nextDouble();
                boolean grown = step > steps / 5; // first they learn to grow, then to deal with trouble
                if (luck < 0.2 || dead(life)) { // the dead teach nothing
                    life = seed();
                } else if (grown && luck < 0.5) {
                    cut(life, random);
                } else if (grown && luck < 0.6) {
                    life = lives[random.nextInt(KINDS)][random.nextInt(LIVES)].clone(); // it was something else until now
                }
                System.arraycopy(life, 0, worlds, kind * WORLD, WORLD);
            }
            // tag::training[]
            Tensor world = Tensor.of(worlds, KINDS, Cells.STATE, SIDE, SIDE);
            Tensor wanted = Tensor.of(kinds, KINDS, KINDS, SIDE, SIDE);
            for (int i = 0; i < length; i += TOGETHER) {
                var dice = random.longs(TOGETHER).mapToObj(Tensor::seed).toArray(Tensor[]::new);
                world = Grad.checkpoint(in -> { // to save memory, forgets the steps between and repeats them on the way back
                    Tensor now = in[0];
                    for (Tensor die : dice) {
                        now = cells.step(now, wanted, die);
                    }
                    return now;
                }, world);
            }
            Tensor loss = F.mseLoss(world.narrow(1, 0, 4), Tensor.of(goal, KINDS, 4, SIDE, SIDE)); // is it the picture by now?
            loss.backward(); // through every step of every cell
            optimizer.clipGradNorm(0.1f);
            optimizer.step();
            sum += loss.item();
            // end::training[]
            float[] after = world.toFloatArray();
            optimizer.zeroGrad();
            rate.step();
            for (int kind = 0; kind < KINDS; kind++) {
                System.arraycopy(after, kind * WORLD, lives[kind][chosen[kind]] = new float[WORLD], 0, WORLD);
            }
            int report = Math.max(1, Math.min(250, steps / 5));
            if (step % report == 0) {
                System.out.printf("step %,d: loss %.5f, %.0f ms a step%n", step, sum / report, (System.nanoTime() - start) / 1e6 / report);
                sum = 0;
                show(after, result.resolveSibling("training.png"));
                save(cells, result);
                start = System.nanoTime();
            }
        }
        save(cells, result);
        System.out.println("saved " + result.toAbsolutePath());
    }

    /** A single living cell. */
    private static float[] seed() {
        var world = new float[WORLD];
        for (int c = Cells.ALIVE; c < Cells.STATE; c++) {
            world[(c * SIDE + SIDE / 2) * SIDE + SIDE / 2] = 1;
        }
        return world;
    }

    private static boolean dead(float[] world) {
        for (int i = Cells.ALIVE * SIDE * SIDE; i < (Cells.ALIVE + 1) * SIDE * SIDE; i++) {
            if (world[i] > 0.1f) {
                return false;
            }
        }
        return true;
    }

    /** Takes a round piece out. */
    private static void cut(float[] world, SplittableRandom random) {
        double x = random.nextDouble(12, SIDE - 12);
        double y = random.nextDouble(12, SIDE - 12);
        double radius = random.nextDouble(5, 16);
        for (int i = 0; i < SIDE * SIDE; i++) {
            if (Math.hypot(i % SIDE - x, i / SIDE - y) < radius) {
                for (int c = 0; c < Cells.STATE; c++) {
                    world[c * SIDE * SIDE + i] = 0;
                }
            }
        }
    }

    private static void show(float[] worlds, Path file) throws IOException {
        var image = new BufferedImage(KINDS * SIDE, SIDE, BufferedImage.TYPE_INT_RGB);
        for (int i = 0; i < KINDS * SIDE * SIDE; i++) {
            int kind = i / (SIDE * SIDE);
            int at = i % (SIDE * SIDE);
            int color = 0;
            for (int c = 0; c < 3; c++) {
                color = color << 8 | (int) (255 * Math.clamp(worlds[kind * WORLD + c * SIDE * SIDE + at], 0, 1));
            }
            image.setRGB(kind * SIDE + at % SIDE, at / SIDE, color);
        }
        ImageIO.write(image, "png", file.toFile());
    }

    private static void save(Cells cells, Path file) throws IOException {
        var state = new StateDict();
        var weights = cells.parameters();
        for (int i = 0; i < weights.size(); i++) {
            state.put("weights." + i, Tensor.of(weights.get(i).toFloatArray(), weights.get(i).shape().dims()));
        }
        state.save(file);
    }
}

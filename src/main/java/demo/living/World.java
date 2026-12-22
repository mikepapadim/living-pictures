package demo.living;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.io.StateDict;

/** A piece of ground on which creatures grow. Belongs to one thread: jitNN records what a thread computes. */
final class World implements AutoCloseable {

    static final int WIDTH = 208;
    static final int HEIGHT = 112;
    private static final int PLACES = WIDTH * HEIGHT;
    private static final int NEAR = 26; // a creature this close is meant, not the ground beside it

    /** Where a creature was planted, and what it is. */
    record Creature(int kind, int x, int y) {
    }

    private final Cells rule;
    private final int kindCount;
    private final List<Creature> creatures = new ArrayList<>();
    private float[] cells = new float[Cells.STATE * PLACES]; // number after number, each for all places
    private float[] kinds;
    private long steps;

    World(int kindCount, String weights) throws IOException {
        this.kindCount = kindCount;
        rule = new Cells(kindCount);
        rule.train(false);
        Path file = Files.createTempFile("living", ".safetensors");
        try (var in = World.class.getResourceAsStream(weights)) {
            Files.copy(in, file, StandardCopyOption.REPLACE_EXISTING);
            var state = StateDict.load(file);
            var parameters = rule.parameters();
            for (int i = 0; i < parameters.size(); i++) {
                parameters.get(i).copyFrom(state.tensor("weights." + i).toFloatArray());
            }
        } finally {
            Files.delete(file);
        }
        settle();
    }

    // tag::world[]
    /** Every cell looks around and changes, {@code count} times. Returns red, green, blue and alive, plane after plane. */
    float[] live(int count) {
        if (count > 0) {
            cells = Grad.inference(() -> {
                Tensor now = Tensor.of(cells, 1, Cells.STATE, HEIGHT, WIDTH);
                Tensor wanted = Tensor.of(kinds, 1, kindCount, HEIGHT, WIDTH);
                for (int i = 0; i < count; i++) {
                    now = rule.step(now, wanted, Tensor.seed(steps++));
                }
                return now;
            }).toFloatArray();
        }
        return Arrays.copyOf(cells, 4 * PLACES);
    }

    /** On free ground, one living cell. On a creature, its cells are told to be something else from now on. */
    void plant(int kind, int x, int y) {
        for (int i = 0; i < creatures.size(); i++) {
            var there = creatures.get(i);
            if (Math.hypot(there.x - x, there.y - y) < NEAR) {
                creatures.set(i, new Creature(kind, there.x, there.y));
                settle();
                if (!livesAround(there)) {
                    sow(there.x, there.y);
                }
                return;
            }
        }
        creatures.add(new Creature(kind, x, y));
        settle();
        sow(x, y);
    }

    /** Kills the cells in a circle. What is left has to deal with it. */
    void cut(float x, float y, float radius) {
        for (int i = 0; i < PLACES; i++) {
            if (Math.hypot(i % WIDTH - x, i / WIDTH - y) < radius) {
                for (int c = 0; c < Cells.STATE; c++) {
                    cells[c * PLACES + i] = 0;
                }
            }
        }
    }
    // end::world[]

    void clear() {
        creatures.clear();
        Arrays.fill(cells, 0);
        settle();
    }

    int creatures() {
        return creatures.size();
    }

    private void sow(int x, int y) {
        for (int c = 0; c < Cells.STATE; c++) {
            cells[(c * HEIGHT + y) * WIDTH + x] = c < Cells.ALIVE ? 0 : 1;
        }
    }

    private boolean livesAround(Creature creature) {
        for (int y = Math.max(0, creature.y - NEAR); y < Math.min(HEIGHT, creature.y + NEAR); y++) {
            for (int x = Math.max(0, creature.x - NEAR); x < Math.min(WIDTH, creature.x + NEAR); x++) {
                if (cells[(Cells.ALIVE * HEIGHT + y) * WIDTH + x] > 0.1f) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Each place belongs to the closest creature. */
    private void settle() {
        var map = new float[kindCount * PLACES];
        for (int i = 0; i < PLACES && !creatures.isEmpty(); i++) {
            var closest = creatures.getFirst();
            double least = Double.MAX_VALUE;
            for (var creature : creatures) {
                double distance = Math.hypot(creature.x - i % WIDTH, creature.y - i / WIDTH);
                if (distance < least) {
                    least = distance;
                    closest = creature;
                }
            }
            map[closest.kind * PLACES + i] = 1;
        }
        kinds = map;
    }

    @Override
    public void close() {
        rule.close();
    }
}

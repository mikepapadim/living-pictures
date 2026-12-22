package demo.living;

import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.List;

import javax.imageio.ImageIO;

/** The pictures that the cells learn to grow. */
final class Creatures {

    static final List<String> NAMES = List.of("gecko", "butterfly", "octopus", "fish", "hibiscus", "ladybug", "parrot", "turtle");

    private Creatures() {
    }

    /** Red, green, blue and alive, plane after plane, each from 0 to 1; colours are multiplied by alive. */
    static float[] picture(String name, int side, int size) throws IOException {
        BufferedImage image;
        try (var in = Creatures.class.getResourceAsStream("/creatures/" + name + ".png")) {
            image = ImageIO.read(in);
        }
        // halve until it is close: a single big step would skip pixels
        while (image.getWidth() >= 2 * size) {
            image = scale(image, image.getWidth() / 2, image.getWidth() / 2, 0);
        }
        image = scale(image, side, size, (side - size) / 2);
        var planes = new float[4 * side * side];
        for (int y = 0; y < side; y++) {
            for (int x = 0; x < side; x++) {
                int color = image.getRGB(x, y);
                float alive = (color >>> 24) / 255f;
                for (int c = 0; c < 3; c++) {
                    planes[(c * side + y) * side + x] = (color >> (16 - 8 * c) & 255) / 255f * alive;
                }
                planes[(3 * side + y) * side + x] = alive;
            }
        }
        return planes;
    }

    private static BufferedImage scale(BufferedImage image, int side, int size, int margin) {
        var scaled = new BufferedImage(side, side, BufferedImage.TYPE_INT_ARGB);
        var pen = scaled.createGraphics();
        pen.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        pen.drawImage(image, margin, margin, size, size, null);
        pen.dispose();
        return scaled;
    }
}

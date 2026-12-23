# Living Pictures

Plant a creature. It grows from a single cell. Cut it in half and it heals. Nobody tells the cells what to do: each one sees only its
eight neighbours, and all follow the same small rule, which a neural network learned.

It is all Java. The rule is built, trained and run with [jitNN](https://github.com/beestream-ai/jitNN).
[TornadoVM](https://github.com/beehive-lab/TornadoVM) compiles it for the GPU while the program runs, and a
[Quarkus](https://quarkus.io) server puts it on a page.

![Creatures grow from single cells, are cut and heal](media/living-pictures.gif)

[The same as a video](media/living-pictures.mp4)

## Run it

With [JBang](https://www.jbang.dev), without cloning anything:

```bash
jbang living@mikepapadim/living-pictures
```

Or from a clone:

```bash
git clone https://github.com/mikepapadim/living-pictures && cd living-pictures
jbang living
```

Then open http://localhost:8088. The trained rule is in this repository and has 18,704 numbers. TornadoVM comes from Maven Central;
there is no SDK to install.

You need Linux x86-64, an NVIDIA GPU and its driver, and the CUDA toolkit 12.6 or newer. JBang fetches JDK 25 if you do not have it.

**Mac:** the Metal driver for Apple silicon is included, but nobody has run this demo on a Mac yet.
[MAC_TESTING.md](MAC_TESTING.md) lists what is left to test.

`PORT` changes the port. The server listens on localhost only.

### Start faster with Leyden

```bash
./run.sh
```

The first run builds the demo and records an [AOT cache](https://openjdk.org/jeps/514). Later runs start from that cache. It needs
JDK 25 on the `PATH` or in `JAVA_HOME`. `./run.sh --plain` starts without the cache.

| Median of 5 starts, RTX 3070, JDK 25.0.2 | Without | With |
|---|---:|---:|
| The page answers | 523 ms | 164 ms |
| The cells live on the GPU | 2.5 s | 1.7 s |

The page shows these times for its own start. The kernels are still compiled for the GPU at each start; the cache does not cover them.

## Try

1. **Plant something.** Choose a creature and click on the ground.
2. **Take the knife** and drag across it. Let go and wait.
3. **Plant two close together** and see who wins the cells between them.
4. **Press "Show cells"** to see the dots as what they are.
5. **Show the code.** The rule, the world and the training.

## How it works

1. **A cell is 16 numbers:** red, green, blue, how alive it is, and twelve more that the cells use as they like.
2. **A step looks around.** Each cell sees its own numbers and how they slope to the left, right, top and bottom. Two small layers turn that
   and the kind of creature into a change of its 16 numbers.
3. **There is no clock.** In every step a random half of the cells sits out, so the rule cannot rely on them moving together.
4. **Nobody holds the whole picture.** The parts of a creature agree through their neighbours alone.

It learned by growing: start from one cell, take 72 steps, compare with the picture, and correct the rule through all 72 steps. Some worlds
were damaged before they went on, and that is how it learned to heal. The idea is from
[Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) by Mordvintsev and others (2020). Here one rule grows eight creatures.

The rule is [one file](src/main/java/demo/living/Cells.java).

## Train it yourself

```bash
jbang living --train
```

`STEPS` sets how long it trains; the default is 8,000. Copy the `living.safetensors` that it writes to `src/main/resources`.

## Pictures and license

The creatures are from [Noto Emoji](https://github.com/googlefonts/noto-emoji) by Google, Apache License 2.0. The code is under the
[Apache License 2.0](LICENSE).

See also [Finish My Doodle](https://github.com/mikepapadim/finish-my-doodle): a network that finishes your drawings.

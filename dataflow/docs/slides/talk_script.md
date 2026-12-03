# ResNet-8 on the KR260: 7-minute talk script

Same text as the speaker notes in `resnet8_optimizations.pptx` (slides 1–17; 18–22 are hidden backup).
About 950 words, roughly 7 minutes at a relaxed pace. Times in brackets are targets per slide.

<!-- slide 1 -->
**1. Title** [~10 s]
Hi! Our project is about making a small image-recognition network, ResNet-8, run fast on an FPGA, the Kria KR260. We built it three times: a baseline, a pipelined version, and a version with smaller numbers. Each one fixes the problem of the one before.

<!-- slide 2 -->
**2. ResNet-8** [~25 s]
Here's the network. It looks at a tiny 32 by 32 color image and says which of 10 classes it is: cat, ship, truck, and so on. It's a first convolution, three stacks with a shortcut around each, then a classifier. One image takes about 12.5 million multiply-adds. Our trained model gets 86 percent, and that's the accuracy we want to keep.

<!-- slide 3 -->
**3. One convolution output** [~20 s]
Almost all of that work is convolutions. For one output value: take a 3 by 3 window of the input across all channels, multiply it by the weights, and add everything up. Then repeat for every pixel and every output channel. So the whole game is doing these multiply-adds faster.

<!-- slide 4 -->
**4. Baseline** [~25 s]
Our baseline uses one engine for everything. It does one multiply-add at a time, about 10 clock cycles each, layer after layer. That's 1.25 seconds per image. Slow. And notice it already uses 81 percent of the chip's on-chip memory, called BRAM. Remember that: memory comes back later.

<!-- slide 5 -->
**5. Pipelining** [~30 s]
First tool: pipelining. Think of an assembly line. While one multiply-add is being added, the next one is being multiplied and the one after that is being read. So one finishes every cycle instead of every ten. There's a catch: each add needs the previous sum, and a float add takes 4 cycles. So we alternate between output channels, and back-to-back adds don't wait on each other. Keep this catch in mind; it comes back.

<!-- slide 6 -->
**6. Parallel work** [~20 s]
Second tool: do many at once. We copy the multiplier, here 16 times. But a memory block only has two ports, so we split the data into banks, and every multiplier gets fed every cycle.

<!-- slide 7 -->
**7. Data reuse** [~20 s]
Third tool: reuse data. Neighboring windows overlap, so each pixel is needed up to 9 times. We keep just the last 3 rows on chip and slide the window along them. Every pixel is read once, and we never have to store a whole layer's output.

<!-- slide 8 -->
**8. Dataflow** [~30 s]
Now the big idea. Instead of one engine doing every layer in turn, every layer gets its own hardware, connected by small queues called FIFOs. It's an assembly line for whole images: while stack 3 works on image 1, stack 2 already has image 2, and the first layer has image 4. In the same time, the baseline finishes 3 images and the pipeline finishes 11.

<!-- slide 9 -->
**9. Shortcuts need a waiting line** [~20 s]
One complication: the shortcuts. The skipped data has to wait in a queue while the two convolutions work. If the queue is too short, it fills up and the whole pipeline freezes: a deadlock. We tested this in C++ and sized each queue, about 1,500 values for the first stack.

<!-- slide 10 -->
**10. Balancing** [~20 s]
In a pipeline, the slowest layer sets the pace, so we balance it: bigger layers get more multipliers. On the right: adding multipliers helps up to a point, and then the speed levels off.

<!-- slide 11 -->
**11. Dataflow result** [~25 s]
So we synthesized it. Good news: one image every 3.7 milliseconds, 269 images per second. That's 336 times faster than the baseline, and it meets the 100 megahertz clock. Bad news: look at the last bar. It needs 352 memory blocks, and the chip only has 288. It doesn't fit.

<!-- slide 12 -->
**12. Why** [~30 s]
Why? Both problems come from 32-bit floats. On the left: the weights of stack 3 alone take 200 of the 352 blocks. On the right: five layers ran twice as slow as planned. That's the catch from pipelining. A float add takes 4 cycles, and these layers only had 4 sums to rotate through, so they waited every other cycle. The answer to both problems: use fewer bits.

<!-- slide 13 -->
**13. Fewer bits** [~20 s]
Fixed-point numbers are just integers with a fixed decimal point. With 8 bits instead of 32, accuracy drops only 0.17 points, a multiply-add needs one DSP, the chip's built-in multiplier block, instead of five, and the weights take a quarter of the memory. And an integer add takes one cycle, so the pipeline never waits.

<!-- slide 14 -->
**14. How low can we go?** [~15 s]
So how low can we go? Accuracy holds down to 8 bits, then falls off a cliff below 6. But that's with the same width in every layer…

<!-- slide 15 -->
**15. Not all layers are equal** [~25 s]
…and the layers are not equal. We squeezed one layer at a time down to 4 bits. The biggest layer, holding half of all the weights, loses only half a point. The first layer, with less than 1 percent of the weights, falls apart. So: spend bits where they matter.

<!-- slide 16 -->
**16. Mixed precision** [~30 s]
That's mixed precision. A search picked the bits for each layer: 4 bits for the big layer, 8 for the sensitive ones, 6 to 8 everywhere else. We built it in HLS, and it gives exactly the same answers as our Python model on all 10,000 test images: 84.9 percent, only 1.2 points below float. Six bits everywhere would lose 6.6. And memory drops from 352 blocks to 100. It fits.

<!-- slide 17 -->
**17. Results** [~35 s]
Putting it all together: same chip, same clock, three designs. The baseline takes 1.25 seconds per image. Dataflow is 336 times faster but doesn't fit. Dataflow with mixed precision fits: about a third of the memory, a fifth of the DSPs, and a third less logic. And it's even faster: 462 images per second, almost 580 times the baseline, because integer adds never make the pipeline wait. All for 1.2 points of accuracy. Next, we run it on the real board. Thank you!

---
**If asked "why not just 8 bits everywhere?"** It would fit too (estimated ~128 blocks; we didn't synthesize it) at 85.97 %. Mixed precision used 100 blocks, about 20 % less, for about one point; that matters more as we add parallelism, since memory then grows.

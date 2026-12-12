import argparse
import numpy as np
import matplotlib.pyplot as plt
def mandelbrot(width,height,xmin,xmax,ymin,ymax,max_iter=300):
    #1.create the x and y coordinates for our grid
    x=np.linspace(xmin,xmax,width)
    y=np.linspace(ymin,ymax,height)
    #2. turn the grid into complex number(real+imaginary)
    #np.newaxis helps us create a 2D grid out of 1D arrays
    c=x[np.newaxis,:]+1j*y[:,np.newaxis]
    #3. start z at zero for all points at the same time
    Z=np.zeros_like(c,dtype=np.complex128)
    #4.Create a grid to store the iterarion counts and a mask for points that haven't escaped 
    iters=np.full(c.shape,max_iter,dtype=int)
    mask=np.ones(c.shape,dtype=bool)

    #5. the mandelbrot loop
    for i in range(max_iter):
        #only do the math for the points that are still "alive"
        Z[mask]=Z[mask]*Z[mask]+c[mask]

        #check which points have "escaped"(magnitude>2)
        escaped=np.abs(Z)>2.0
        #record the step they escaped
        iters[mask & escaped]=i
        #remove the escaped points from the mask
        mask &=~escaped
    return iters,Z
def main():
    parser=argparse.ArgumentParser(description="Gene rate a Mandelbrot Fractal")
    #Setup the argument
    parser.add_argument("--width",type=int,default=800,help="Width of image")
    parser.add_argument("--height",type=int,default=600,help="Height of image")
    parser.add_argument("--iter",type=int,default=100,help="Max iterations")
    parser.add_argument("--out",type=str,default="fractal.png",help="Output file name")
    args=parser.parse_args()
    print(f"Genterating fractal at {args.width}x{args.height} with {args.iter} iterations...")
    #Run the math using the terminal arguments
    #Notice we are using -2.5,1.0,etc to go back to the full fractal view)
    fractal_image,Z_final=mandelbrot(args.width,args.height,-2.5,1.0,-1.25,1.25,args.iter)
    #Smooth coloring
    with np.errstate(invalid='ignore', divide='ignore'):
        smooth_values = fractal_image + 1 - np.log2(np.log2(np.abs(Z_final)))
    
    # Use args.iter instead of hardcoded 300
    interior = fractal_image == args.iter
    smooth_values = np.where(interior, args.iter, smooth_values)
    
    # Draw the image
    plt.figure(figsize=(10, 6))
    plt.imshow(smooth_values, cmap='magma_r', extent=[-2.5, 1.0, -1.25, 1.25], origin='lower', aspect='equal')
    plt.colorbar(label="Iterations")
    plt.title(f"Mandelbrot Fractal ({args.width}x{args.height}, {args.iter} iter)")
    
    # Save and Show
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f"Success! Image saved as {args.out}")
    
    plt.show()

if __name__ == "__main__":
    main()

        
        



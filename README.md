## liquid_experiment

本项目对FLIP PIC APIC和IDP方法进行一个综合性实验

使用Taylor-Green vortex实验

周期性边界:

$$
u(x,0,t)=u(x,2\pi,t)\\
u(0,y,t)=u(2\pi,y,t)\\
p(x,0,t)=p(x,2\pi,t)\\
p(0,y,t)=p(2\pi,y,t)
$$

初始流体速度为

$$
u=u_0(\sin{x}\cos{y},-\cos{x}\sin{y})
$$

初始压强分布为

$$
p=-\frac{\rho_0 u_0^2}{4}(\cos{2x}+\cos{2y})
$$

一定时间演化后

$$
u=u_0\mathrm{e}^{-2\nu t}(\sin{x}\cos{y},-\cos{x}\sin{y})\\
p=-\frac{\rho_0 u_0^2}{4}(\cos{2x}+\cos{2y})e^{-2\nu t}
$$

可视化使用LIC方法
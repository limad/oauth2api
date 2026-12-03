/** Value of `--name=value`, kept whole even when it contains `=`. */
export function argValue(args: string[], name: string): string | undefined {
  const a = args.find((x) => x.startsWith(`${name}=`));
  return a === undefined ? undefined : a.slice(name.length + 1);
}
